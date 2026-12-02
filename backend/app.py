"""SafarSetu Flask Application Entry Point."""

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify
from flask_cors import CORS
from pymongo.errors import PyMongoError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import Config
from backend.database.mongo import init_db
from backend.routes.analytics_routes import analytics_bp
from backend.routes.auth_routes import auth_bp
from backend.routes.health_routes import health_bp
from backend.routes.history_routes import history_bp
from backend.routes.phrasebook_routes import phrasebook_bp
from backend.routes.training_routes import training_bp
from backend.routes.translation_routes import translation_bp


def create_app(force_mock_db: bool = False) -> Flask:
    """Create and configure the Flask app."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = Flask(__name__)
    app.config["SECRET_KEY"] = Config.SECRET_KEY

    CORS(
        app,
        resources={r"/api/*": {"origins": Config.CORS_ORIGINS}},
        supports_credentials=True,
    )

    init_db(force_mock=force_mock_db)

    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(translation_bp)
    app.register_blueprint(phrasebook_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(training_bp)

    @app.errorhandler(PyMongoError)
    def handle_mongo_error(exc):
        return jsonify({"error": "Database operation failed", "details": str(exc)}), 500

    @app.errorhandler(404)
    def handle_not_found(_exc):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def handle_internal_error(exc):
        return jsonify({"error": "Internal server error", "details": str(exc)}), 500

    return app


app = create_app()

if __name__ == "__main__":
    import os

    use_reloader = os.getenv("FLASK_USE_RELOADER", "true").lower() in ("1", "true", "yes")
    is_dev = Config.FLASK_ENV == "development"
    app.run(
        host="0.0.0.0",
        port=Config.FLASK_PORT,
        debug=is_dev,
        use_reloader=(is_dev and use_reloader),
    )
