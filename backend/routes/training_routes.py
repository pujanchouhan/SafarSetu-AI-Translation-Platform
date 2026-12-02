"""Training job API endpoints for initiating and monitoring background NMT training."""

from flask import Blueprint, jsonify, request

from backend.middleware.auth import sanitize_text
from backend.services.training_service import list_all_experiments, training_job_manager

training_bp = Blueprint("training", __name__, url_prefix="/api/training")


@training_bp.get("/jobs")
def get_training_jobs():
    return jsonify(
        {
            "has_running_job": training_job_manager.has_running_job(),
            "jobs": training_job_manager.list_jobs(),
        }
    )


@training_bp.get("/jobs/<job_id>")
def get_training_job(job_id: str):
    job = training_job_manager.get_job(job_id)
    if not job:
        return jsonify({"error": "Training job not found."}), 404
    return jsonify({"job": job})


@training_bp.post("/jobs")
def start_training_job():
    data = request.get_json(silent=True) or {}
    target_lang = sanitize_text(data.get("target_language", "hi"), max_length=10).lower()
    architecture = sanitize_text(data.get("architecture", "bahdanau"), max_length=20).lower()

    try:
        epochs = max(5, min(int(data.get("epochs", 30)), 100))
        batch_size = max(8, min(int(data.get("batch_size", 32)), 128))
        embedding_dim = max(32, min(int(data.get("embedding_dim", 128)), 512))
        units = max(64, min(int(data.get("units", 192)), 512))
        learning_rate = max(0.0001, min(float(data.get("learning_rate", 0.0015)), 0.01))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid numeric hyperparameter value."}), 400

    try:
        job = training_job_manager.start_job(
            target_lang=target_lang,
            architecture=architecture,
            epochs=epochs,
            batch_size=batch_size,
            embedding_dim=embedding_dim,
            units=units,
            learning_rate=learning_rate,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"message": "Training job started in background", "job": job}), 202


@training_bp.get("/experiments")
def get_experiments():
    return jsonify({"experiments": list_all_experiments()})
