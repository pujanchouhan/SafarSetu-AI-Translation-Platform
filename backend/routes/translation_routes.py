"""Translation, language availability, Whisper + Web Speech voice transcription, and model status endpoints."""

from datetime import datetime, timezone

from flask import Blueprint, g, jsonify, request

from backend.database.mongo import get_db
from backend.middleware.auth import jwt_optional, sanitize_text
from backend.services.nmt_service import nmt_service
from backend.services.whisper_service import whisper_service
from ml.config.model_config import AVAILABLE_ARCHITECTURES, SUPPORTED_LANGUAGES

translation_bp = Blueprint("translation", __name__, url_prefix="/api")


@translation_bp.get("/languages")
def list_languages():
    return jsonify(
        {
            "source_language": {"code": "en", "name": "English"},
            "languages": nmt_service.get_languages_status(),
            "architectures": list(AVAILABLE_ARCHITECTURES),
        }
    )


@translation_bp.get("/model/status")
def model_status():
    return jsonify(nmt_service.get_models_status())


@translation_bp.get("/voice/status")
def voice_status():
    return jsonify(whisper_service.get_status())


@translation_bp.post("/translate")
@jwt_optional
def translate():
    data = request.get_json(silent=True) or {}
    text = sanitize_text(data.get("text", ""), max_length=400)
    target_lang = sanitize_text(data.get("target_language", "hi"), max_length=10).lower()
    source_lang = sanitize_text(data.get("source_language", "en"), max_length=10).lower()
    architecture = sanitize_text(data.get("model", "auto"), max_length=20).lower() or "auto"
    save_history = bool(data.get("save_history", True))

    if not text:
        return jsonify({"error": "Please enter an English sentence to translate."}), 400
    if not any(ch.isalpha() for ch in text):
        return jsonify(
            {
                "error": "Please enter valid English words or phrases (symbols or numbers alone cannot be translated).",
                "suggestions": [
                    "Where is the railway station?",
                    "I need medical help.",
                    "Where is the nearest hospital?",
                ],
            }
        ), 400
    if source_lang != "en":
        return jsonify(
            {
                "error": "SafarSetu NMT currently supports English as the source language.",
                "supported_source": "en",
            }
        ), 400
    if target_lang not in SUPPORTED_LANGUAGES:
        return jsonify({"error": f"Unsupported target language: {target_lang}"}), 400
    allowed_model_choices = {
        "auto",
        *AVAILABLE_ARCHITECTURES,
        *(f"{arch}_finetuned" for arch in AVAILABLE_ARCHITECTURES),
        *(f"{arch}_original" for arch in AVAILABLE_ARCHITECTURES),
    }
    if architecture not in allowed_model_choices:
        return jsonify({"error": f"Unsupported model architecture: {architecture}"}), 400

    result = nmt_service.translate(
        text=text,
        target_lang=target_lang,
        architecture=architecture,
    )

    if result.get("success") and save_history and g.current_user:
        db = get_db()
        history_doc = {
            "user_id": g.current_user["id"],
            "source_text": text,
            "translated_text": result["translated_text"],
            "source_language": "en",
            "target_language": target_lang,
            "model_name": result.get("model_name", "unknown"),
            "engine": result.get("engine", "unknown"),
            "created_at": datetime.now(timezone.utc),
        }
        inserted = db.translation_history.insert_one(history_doc)
        result["history_id"] = str(inserted.inserted_id)

    status_code = 200 if result.get("success") else 422
    return jsonify(result), status_code


@translation_bp.post("/voice/transcribe")
@jwt_optional
def voice_transcribe():
    """Transcribe uploaded audio using local faster-whisper OR normalize Web Speech transcripts,
    then optionally pass the transcription to the SafarSetu translation engine.
    """
    uploaded_file = request.files.get("audio") or request.files.get("file")

    if uploaded_file is not None:
        raw_bytes = uploaded_file.read()
        target_lang = sanitize_text(request.form.get("target_language", "hi"), max_length=10).lower()
        architecture = sanitize_text(request.form.get("model", "auto"), max_length=20).lower() or "auto"
        source_lang = sanitize_text(request.form.get("source_language", "en"), max_length=10).lower() or "en"
        auto_translate = str(request.form.get("translate", "true")).lower() in ("1", "true", "yes")

        try:
            asr_res = whisper_service.transcribe_bytes(
                raw_bytes=raw_bytes,
                filename=uploaded_file.filename or "recording.wav",
                language=source_lang,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc), "speech_api_mode": "faster-whisper"}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc), "speech_api_mode": "faster-whisper"}), 503

        transcript = sanitize_text(asr_res["transcript"], max_length=400)
        if not transcript:
            return (
                jsonify(
                    {
                        "error": "No clear speech was detected in the uploaded audio.",
                        "speech_api_mode": "faster-whisper",
                        "asr": asr_res,
                    }
                ),
                422,
            )

        response = {
            "transcript": transcript,
            "source_language": asr_res.get("detected_language", "en"),
            "speech_api_mode": "faster-whisper",
            "asr": asr_res,
        }
    else:
        data = request.get_json(silent=True) or request.form or {}
        transcript = sanitize_text(data.get("transcript", ""), max_length=400)
        target_lang = sanitize_text(data.get("target_language", "hi"), max_length=10).lower()
        architecture = sanitize_text(data.get("model", "auto"), max_length=20).lower() or "auto"
        auto_translate = str(data.get("translate", "true")).lower() in ("1", "true", "yes")

        if not transcript:
            return jsonify({"error": "Provide an audio file or a recognized transcript."}), 400

        response = {
            "transcript": transcript,
            "source_language": "en",
            "speech_api_mode": "browser_web_speech",
        }

    if auto_translate and target_lang in SUPPORTED_LANGUAGES:
        translation = nmt_service.translate(
            text=transcript,
            target_lang=target_lang,
            architecture=architecture,
        )
        response["translation"] = translation
        if translation.get("success") and g.current_user:
            db = get_db()
            db.translation_history.insert_one(
                {
                    "user_id": g.current_user["id"],
                    "source_text": transcript,
                    "translated_text": translation["translated_text"],
                    "source_language": "en",
                    "target_language": target_lang,
                    "model_name": translation.get("model_name", "voice_translate"),
                    "engine": translation.get("engine", "voice"),
                    "created_at": datetime.now(timezone.utc),
                }
            )

    return jsonify(response)
