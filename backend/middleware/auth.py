"""Password hashing, JWT authentication decorators, and input sanitization."""

from datetime import datetime, timedelta, timezone
from functools import wraps
import re
from typing import Callable, Optional

import bcrypt
from bson import ObjectId
from flask import g, jsonify, request
import jwt

from backend.config import Config
from backend.database.mongo import get_db

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: str, max_length: int = 500) -> str:
    """Strip unsafe control characters and cap input length."""
    if not isinstance(value, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    return cleaned[:max_length]


def hash_password(plain_password: str) -> str:
    """Hash a password with bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: str, username: str, email: str) -> str:
    """Generate a signed JWT access token."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "username": username,
        "email": email,
        "iat": now,
        "exp": now + timedelta(hours=Config.JWT_EXPIRATION_HOURS),
    }
    return jwt.encode(payload, Config.JWT_SECRET_KEY, algorithm="HS256")


def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT access token."""
    try:
        return jwt.decode(token, Config.JWT_SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def _extract_bearer_token() -> Optional[str]:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()
    return None


def jwt_required(fn: Callable) -> Callable:
    """Protect a route so only authenticated users with valid JWTs can access it."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        token = _extract_bearer_token()
        if not token:
            return jsonify({"error": "Authentication required", "code": "AUTH_REQUIRED"}), 401
        payload = decode_access_token(token)
        if not payload:
            return jsonify({"error": "Invalid or expired token", "code": "INVALID_TOKEN"}), 401

        db = get_db()
        try:
            user = db.users.find_one({"_id": ObjectId(payload["sub"])})
        except Exception:
            user = None
        if not user:
            return jsonify({"error": "User account not found", "code": "USER_NOT_FOUND"}), 401

        g.current_user = {
            "id": str(user["_id"]),
            "username": user["username"],
            "email": user["email"],
        }
        return fn(*args, **kwargs)

    return wrapper


def jwt_optional(fn: Callable) -> Callable:
    """Attach g.current_user when a valid JWT is present, or None for guest access."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        g.current_user = None
        token = _extract_bearer_token()
        if token:
            payload = decode_access_token(token)
            if payload:
                db = get_db()
                try:
                    user = db.users.find_one({"_id": ObjectId(payload["sub"])})
                except Exception:
                    user = None
                if user:
                    g.current_user = {
                        "id": str(user["_id"]),
                        "username": user["username"],
                        "email": user["email"],
                    }
        return fn(*args, **kwargs)

    return wrapper
