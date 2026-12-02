"""MongoDB connection manager with Atlas, Community Server, Docker Compose, and mongomock support."""

import logging
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import mongomock
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from backend.config import Config

logger = logging.getLogger(__name__)

_client = None
_db: Optional[Database] = None
_db_mode: str = "uninitialized"
_last_connection_note: Optional[str] = None


def _sanitize_uri_target(uri: str) -> str:
    """Return host/port summary without leaking database passwords."""
    try:
        parsed = urlparse(uri)
        host = parsed.hostname or "localhost"
        port = f":{parsed.port}" if parsed.port else ""
        scheme = parsed.scheme or "mongodb"
        return f"{scheme}://{host}{port}"
    except Exception:
        return "mongodb"


def init_db(force_mock: bool = False) -> Tuple[Database, str]:
    """Initialize MongoDB connection (fail fast in production; optional mongomock in dev/test)."""
    global _client, _db, _db_mode, _last_connection_note

    if force_mock:
        _client = mongomock.MongoClient()
        _db = _client[Config.MONGO_DB_NAME]
        _db_mode = "mongomock_test"
        _last_connection_note = "In-memory test database"
        _ensure_indexes(_db)
        return _db, _db_mode

    mongo_uri = Config.MONGO_URI
    target = _sanitize_uri_target(mongo_uri)
    is_production = str(Config.FLASK_ENV).strip().lower() == "production"
    allow_fallback = bool(Config.ALLOW_MONGOMOCK_FALLBACK) and not is_production

    try:
        client = MongoClient(
            mongo_uri,
            connectTimeoutMS=3000,
            serverSelectionTimeoutMS=3000,
            socketTimeoutMS=5000,
        )
        client.admin.command("ping")
        _client = client
        _db = client[Config.MONGO_DB_NAME]
        _db_mode = "mongodb_atlas" if "mongodb+srv" in mongo_uri else "mongodb"
        _last_connection_note = f"Connected to {target}"
        _ensure_indexes(_db)
        logger.info("Connected to MongoDB (%s at %s)", _db_mode, target)
    except PyMongoError as exc:
        if not allow_fallback:
            _client = None
            _db = None
            _db_mode = "unavailable"
            reason = (
                "in production mode (silent mongomock fallback is disabled)"
                if is_production
                else "because ALLOW_MONGOMOCK_FALLBACK is false"
            )
            _last_connection_note = f"Persistent MongoDB required at {target} {reason}: {exc}"
            logger.error("MongoDB connection failed at %s %s: %s", target, reason, exc)
            raise RuntimeError(
                f"Persistent MongoDB connection failed at {target} {reason}. "
                "Start MongoDB or configure a valid MONGO_URI."
            ) from exc

        logger.warning(
            "MongoDB not reachable at %s (%s). Using development in-memory mongomock fallback.",
            target,
            exc,
        )
        _client = mongomock.MongoClient()
        _db = _client[Config.MONGO_DB_NAME]
        _db_mode = "mongomock_fallback"
        _last_connection_note = (
            f"MongoDB server unreachable at {target}; "
            "temporary development in-memory mongomock storage is active."
        )
        _ensure_indexes(_db)

    return _db, _db_mode


def _ensure_indexes(db: Database) -> None:
    db.users.create_index([("email", ASCENDING)], unique=True)
    db.users.create_index([("username", ASCENDING)], unique=True)
    db.translation_history.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    db.favorites.create_index(
        [("user_id", ASCENDING), ("phrase", ASCENDING), ("language", ASCENDING)],
        unique=True,
    )


def get_db() -> Database:
    """Return active database handle, initializing if needed."""
    global _db
    if _db is None:
        init_db()
    return _db


def get_db_mode() -> str:
    """Return current database mode ('mongodb', 'mongodb_atlas', or 'mongomock_fallback')."""
    if _db is None:
        init_db()
    return _db_mode


def get_db_status() -> Dict:
    """Return structured persistence metadata for health checks and UI transparency."""
    mode = get_db_mode()
    is_persistent = mode in ("mongodb", "mongodb_atlas")
    labels = {
        "mongodb": "Persistent (MongoDB Server)",
        "mongodb_atlas": "Persistent (MongoDB Atlas)",
        "mongomock_fallback": "Temporary In-Memory (mongomock fallback)",
        "mongomock_test": "Temporary In-Memory (test mode)",
    }
    return {
        "database_mode": mode,
        "is_persistent": is_persistent,
        "storage_type": "persistent" if is_persistent else "temporary",
        "storage_label": labels.get(mode, mode),
        "database_name": Config.MONGO_DB_NAME,
        "target": _sanitize_uri_target(Config.MONGO_URI),
        "note": _last_connection_note,
    }
