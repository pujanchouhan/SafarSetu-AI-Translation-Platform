"""Health check endpoint reporting database persistence, NMT status, and Whisper ASR status."""

from datetime import datetime, timezone
from flask import Blueprint, jsonify

from backend.database.mongo import get_db_status
from backend.services.nmt_service import nmt_service
from backend.services.whisper_service import whisper_service

health_bp = Blueprint("health", __name__, url_prefix="/api")


@health_bp.get("/health")
def health():
    db_status = get_db_status()
    langs = nmt_service.get_languages_status()
    trained_langs = [l["code"] for l in langs if l["neural_model_available"]]
    return jsonify(
        {
            "status": "healthy",
            "service": "SafarSetu Backend API",
            "database_mode": db_status["database_mode"],
            "database": db_status,
            "whisper": whisper_service.get_status(),
            "trained_neural_languages": trained_langs,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
