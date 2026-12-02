"""Backend configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-in-production-32bytes-minimum-key")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", os.getenv("SECRET_KEY", "dev-jwt-change-in-production-32bytes-minimum-key"))
    JWT_EXPIRATION_HOURS = int(os.getenv("JWT_EXPIRATION_HOURS", "24"))
    FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
    FLASK_ENV = os.getenv("FLASK_ENV", "development")

    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "safarsetu")
    ALLOW_MONGOMOCK_FALLBACK = os.getenv("ALLOW_MONGOMOCK_FALLBACK", "true").lower() in (
        "1",
        "true",
        "yes",
    )

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]

    MODEL_CHECKPOINT_DIR = BASE_DIR / os.getenv("MODEL_CHECKPOINT_DIR", "ml/checkpoints")
    DATASETS_DIR = BASE_DIR / os.getenv("DATASETS_DIR", "datasets")
    DEFAULT_NMT_MODEL = os.getenv("DEFAULT_NMT_MODEL", "bahdanau")
    DEFAULT_TARGET_LANGUAGE = os.getenv("DEFAULT_TARGET_LANGUAGE", "hi")
    USE_FINETUNED_MODELS = os.getenv("USE_FINETUNED_MODELS", "true").lower() in (
        "1",
        "true",
        "yes",
    )
