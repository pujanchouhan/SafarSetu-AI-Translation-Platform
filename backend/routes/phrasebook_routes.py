"""Phrasebook and Emergency Assistance routes."""

from flask import Blueprint, jsonify, request

from backend.middleware.auth import sanitize_text
from backend.services.phrasebook_service import phrasebook_service
from ml.config.model_config import SUPPORTED_LANGUAGES

phrasebook_bp = Blueprint("phrasebook", __name__, url_prefix="/api")


@phrasebook_bp.get("/phrasebook")
def get_phrasebook():
    category = sanitize_text(request.args.get("category", ""), max_length=50)
    language = sanitize_text(request.args.get("language", ""), max_length=10).lower()
    query = sanitize_text(request.args.get("q", ""), max_length=100)

    phrases = phrasebook_service.list_phrases(
        category=category or None,
        language=language or None,
        query=query or None,
    )
    categories = sorted({item.get("category", "General") for item in phrasebook_service.list_phrases()})
    return jsonify(
        {
            "total": len(phrases),
            "categories": categories,
            "phrases": phrases,
        }
    )


@phrasebook_bp.get("/emergency")
def get_emergency_phrases():
    language = sanitize_text(request.args.get("language", "hi"), max_length=10).lower()
    if language not in SUPPORTED_LANGUAGES:
        language = "hi"

    groups = phrasebook_service.get_emergency_groups(language=language)
    return jsonify(
        {
            "language": language,
            "language_meta": SUPPORTED_LANGUAGES[language],
            "groups": groups,
            "helplines": [
                {"label": "National Emergency Number", "number": "112"},
                {"label": "Police", "number": "100"},
                {"label": "Ambulance", "number": "108"},
                {"label": "Tourist Helpline (India)", "number": "1363"},
                {"label": "Women Helpline", "number": "1091"},
            ],
        }
    )
