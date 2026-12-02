"""Local open-source Whisper ASR service using faster-whisper (no API key required)."""

import os
from pathlib import Path
import tempfile
import threading
from typing import Dict, Optional

import av
import numpy as np

# Avoid hf_xet hangs on Windows networks during first-time CTranslate2 model download
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac", ".mp4", ".aac"}
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB


def _decode_audio_16k_mono(file_path: str) -> np.ndarray:
    """Decode any supported audio container into a 16 kHz mono float32 NumPy array via PyAV."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(file_path, mode="r") as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in uploaded file.")
        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        # Flush resampler
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm = np.concatenate(chunks)
    return pcm.astype(np.float32) / 32768.0


class WhisperService:
    """Lazy-loading local Whisper transcription engine powered by faster-whisper."""

    def __init__(self, model_size: Optional[str] = None):
        self.model_size = model_size or os.getenv("WHISPER_MODEL_SIZE", "tiny")
        self._model = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    def _get_model(self):
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel

                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                        local_files_only=True,
                    )
                except Exception:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                    )
                self._load_error = None
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                raise RuntimeError(f"Failed to initialize Whisper model: {exc}") from exc

    def get_status(self) -> Dict:
        try:
            import faster_whisper  # noqa: F401
            installed = True
        except ImportError:
            installed = False

        return {
            "installed": installed,
            "engine": "faster-whisper",
            "model_size": self.model_size,
            "loaded": self._model is not None,
            "requires_api_key": False,
            "allowed_extensions": sorted(ALLOWED_AUDIO_EXTENSIONS),
            "max_size_mb": MAX_AUDIO_BYTES // (1024 * 1024),
            "last_error": self._load_error,
        }

    def validate_audio_upload(self, filename: str, raw_bytes: bytes) -> None:
        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
            )
        if not raw_bytes:
            raise ValueError("Uploaded audio file is empty.")
        if len(raw_bytes) > MAX_AUDIO_BYTES:
            raise ValueError(
                f"Audio file exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB."
            )

    def transcribe_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        language: Optional[str] = "en",
    ) -> Dict:
        """Validate, decode, and transcribe audio bytes using local faster-whisper."""
        self.validate_audio_upload(filename, raw_bytes)
        ext = Path(filename).suffix.lower() or ".wav"
        model = self._get_model()

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            audio_float32 = _decode_audio_16k_mono(tmp_path)
            if audio_float32.size == 0:
                raise ValueError("Decoded audio contains no samples.")

            segments, info = model.transcribe(
                audio_float32,
                language=language if language and language != "auto" else None,
                beam_size=3,
                vad_filter=True,
            )
            text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
            transcript = " ".join(text_parts).strip()

            return {
                "transcript": transcript,
                "detected_language": getattr(info, "language", language or "en"),
                "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
                "duration_seconds": round(float(getattr(info, "duration", 0.0)), 2),
                "asr_engine": "faster-whisper",
                "model_size": self.model_size,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


whisper_service = WhisperService()
