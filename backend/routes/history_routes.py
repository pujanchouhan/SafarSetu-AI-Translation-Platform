"""Translation history and saved favorites routes backed by MongoDB."""

from datetime import datetime, timezone

from bson import ObjectId
from flask import Blueprint, g, jsonify, request
from pymongo.errors import DuplicateKeyError

from backend.database.mongo import get_db
from backend.middleware.auth import jwt_required, sanitize_text

history_bp = Blueprint("history", __name__, url_prefix="/api")


def _serialize_history(doc) -> dict:
    created = doc.get("created_at")
    return {
        "id": str(doc["_id"]),
        "user_id": doc.get("user_id"),
        "source_text": doc.get("source_text", ""),
        "translated_text": doc.get("translated_text", ""),
        "source_language": doc.get("source_language", "en"),
        "target_language": doc.get("target_language", "hi"),
        "model_name": doc.get("model_name", ""),
        "engine": doc.get("engine", ""),
        "created_at": created.isoformat() if isinstance(created, datetime) else str(created),
    }


@history_bp.get("/history")
@jwt_required
def list_history():
    db = get_db()
    query = {"user_id": g.current_user["id"]}

    lang = sanitize_text(request.args.get("language", ""), max_length=10).lower()
    search_q = sanitize_text(request.args.get("q", ""), max_length=120)
    date_filter = sanitize_text(request.args.get("date", ""), max_length=20)

    if lang and lang != "all":
        query["target_language"] = lang

    docs = list(db.translation_history.find(query).sort("created_at", -1).limit(200))
    items = [_serialize_history(d) for d in docs]

    if search_q:
        q_low = search_q.lower()
        items = [
            item
            for item in items
            if q_low in item["source_text"].lower()
            or q_low in item["translated_text"].lower()
        ]
    if date_filter:
        items = [item for item in items if item["created_at"].startswith(date_filter)]

    return jsonify({"total": len(items), "items": items})


@history_bp.post("/history")
@jwt_required
def create_history():
    data = request.get_json(silent=True) or {}
    source_text = sanitize_text(data.get("source_text", ""), max_length=400)
    translated_text = sanitize_text(data.get("translated_text", ""), max_length=500)
    source_language = sanitize_text(data.get("source_language", "en"), max_length=10).lower()
    target_language = sanitize_text(data.get("target_language", "hi"), max_length=10).lower()
    model_name = sanitize_text(data.get("model_name", "manual"), max_length=60)

    if not source_text or not translated_text:
        return jsonify({"error": "source_text and translated_text are required."}), 400

    db = get_db()
    doc = {
        "user_id": g.current_user["id"],
        "source_text": source_text,
        "translated_text": translated_text,
        "source_language": source_language,
        "target_language": target_language,
        "model_name": model_name,
        "created_at": datetime.now(timezone.utc),
    }
    res = db.translation_history.insert_one(doc)
    doc["_id"] = res.inserted_id
    return jsonify({"item": _serialize_history(doc)}), 201


@history_bp.delete("/history/<record_id>")
@jwt_required
def delete_history_item(record_id: str):
    try:
        oid = ObjectId(record_id)
    except Exception:
        return jsonify({"error": "Invalid history record ID."}), 400

    db = get_db()
    res = db.translation_history.delete_one(
        {"_id": oid, "user_id": g.current_user["id"]}
    )
    if res.deleted_count == 0:
        return jsonify({"error": "History record not found."}), 404
    return jsonify({"deleted": True, "id": record_id})


@history_bp.delete("/history")
@jwt_required
def clear_history():
    db = get_db()
    res = db.translation_history.delete_many({"user_id": g.current_user["id"]})
    return jsonify({"deleted_count": res.deleted_count})


@history_bp.get("/favorites")
@jwt_required
def list_favorites():
    db = get_db()
    docs = list(
        db.favorites.find({"user_id": g.current_user["id"]}).sort("created_at", -1)
    )
    items = [
        {
            "id": str(d["_id"]),
            "phrase": d.get("phrase", ""),
            "translated_text": d.get("translated_text", ""),
            "category": d.get("category", "General"),
            "language": d.get("language", "hi"),
            "created_at": d["created_at"].isoformat()
            if isinstance(d.get("created_at"), datetime)
            else str(d.get("created_at", "")),
        }
        for d in docs
    ]
    return jsonify({"total": len(items), "items": items})


@history_bp.post("/favorites")
@jwt_required
def add_favorite():
    data = request.get_json(silent=True) or {}
    phrase = sanitize_text(data.get("phrase", ""), max_length=400)
    translated_text = sanitize_text(data.get("translated_text", ""), max_length=500)
    category = sanitize_text(data.get("category", "General"), max_length=60)
    language = sanitize_text(data.get("language", "hi"), max_length=10).lower()

    if not phrase:
        return jsonify({"error": "phrase is required."}), 400

    db = get_db()
    doc = {
        "user_id": g.current_user["id"],
        "phrase": phrase,
        "translated_text": translated_text,
        "category": category,
        "language": language,
        "created_at": datetime.now(timezone.utc),
    }
    try:
        res = db.favorites.insert_one(doc)
        fav_id = str(res.inserted_id)
    except DuplicateKeyError:
        existing = db.favorites.find_one(
            {"user_id": g.current_user["id"], "phrase": phrase, "language": language}
        )
        fav_id = str(existing["_id"]) if existing else ""
        return jsonify({"message": "Already in favorites", "id": fav_id}), 200

    return (
        jsonify(
            {
                "item": {
                    "id": fav_id,
                    "phrase": phrase,
                    "translated_text": translated_text,
                    "category": category,
                    "language": language,
                    "created_at": doc["created_at"].isoformat(),
                }
            }
        ),
        201,
    )


@history_bp.delete("/favorites/<fav_id>")
@jwt_required
def delete_favorite(fav_id: str):
    try:
        oid = ObjectId(fav_id)
    except Exception:
        return jsonify({"error": "Invalid favorite ID."}), 400

    db = get_db()
    res = db.favorites.delete_one({"_id": oid, "user_id": g.current_user["id"]})
    if res.deleted_count == 0:
        return jsonify({"error": "Favorite not found."}), 404
    return jsonify({"deleted": True, "id": fav_id})
