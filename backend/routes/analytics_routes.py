"""AI model analytics and live dashboard statistics routes."""

from flask import Blueprint, g, jsonify, request

from backend.middleware.auth import jwt_optional, sanitize_text
from backend.services.analytics_service import get_dashboard_stats, get_model_analytics
from ml.config.model_config import SUPPORTED_LANGUAGES

analytics_bp = Blueprint("analytics", __name__, url_prefix="/api")


@analytics_bp.get("/analytics")
def analytics():
    lang = sanitize_text(request.args.get("language", "hi"), max_length=10).lower()
    if lang not in SUPPORTED_LANGUAGES:
        lang = "hi"
    return jsonify(get_model_analytics(target_lang=lang))


@analytics_bp.get("/dashboard")
@jwt_optional
def dashboard():
    user_id = g.current_user["id"] if g.current_user else None
    return jsonify(get_dashboard_stats(user_id=user_id))
