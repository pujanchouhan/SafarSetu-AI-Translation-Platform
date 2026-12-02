"""Central configuration for SafarSetu Neural Machine Translation models."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = BASE_DIR / "datasets"
RAW_DATASETS_DIR = DATASETS_DIR / "raw"
PROCESSED_DATASETS_DIR = DATASETS_DIR / "processed"
CHECKPOINTS_DIR = BASE_DIR / "ml" / "checkpoints"

SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<SOS>": 1,
    "<EOS>": 2,
    "<UNK>": 3,
}

SUPPORTED_LANGUAGES = {
    "hi": {
        "code": "hi",
        "name": "Hindi",
        "native_name": "हिन्दी",
        "script": "Devanagari",
        "speech_lang": "hi-IN",
    },
    "pa": {
        "code": "pa",
        "name": "Punjabi",
        "native_name": "ਪੰਜਾਬੀ",
        "script": "Gurmukhi",
        "speech_lang": "pa-IN",
    },
    "bn": {
        "code": "bn",
        "name": "Bengali",
        "native_name": "বাংলা",
        "script": "Bengali",
        "speech_lang": "bn-IN",
    },
    "ta": {
        "code": "ta",
        "name": "Tamil",
        "native_name": "தமிழ்",
        "script": "Tamil",
        "speech_lang": "ta-IN",
    },
    "te": {
        "code": "te",
        "name": "Telugu",
        "native_name": "తెలుగు",
        "script": "Telugu",
        "speech_lang": "te-IN",
    },
    "mr": {
        "code": "mr",
        "name": "Marathi",
        "native_name": "मराठी",
        "script": "Devanagari",
        "speech_lang": "mr-IN",
    },
}

AVAILABLE_ARCHITECTURES = ("baseline", "bahdanau", "luong")


@dataclass
class NMTConfig:
    """Hyperparameters and paths for Seq2Seq NMT training and inference."""

    target_lang: str = "hi"
    architecture: str = "bahdanau"  # baseline | bahdanau | luong
    embedding_dim: int = 128
    encoder_units: int = 192
    decoder_units: int = 192
    dropout_rate: float = 0.2
    batch_size: int = 32
    epochs: int = 80
    learning_rate: float = 0.0015
    early_stopping_patience: int = 12
    max_source_len: int = 24
    max_target_len: int = 28
    min_word_freq: int = 1
    seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "NMTConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
