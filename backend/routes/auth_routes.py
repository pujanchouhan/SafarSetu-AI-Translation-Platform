"""Authentication routes: registration, login, logout, and current user profile."""

from datetime import datetime, timezone
import re

from flask import Blueprint, g, jsonify, request
from pymongo.errors import DuplicateKeyError

from backend.database.mongo import get_db
from backend.middleware.auth import (
    create_access_token,
    hash_password,
    jwt_required,
    sanitize_text,
    verify_password,
)

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@auth_bp.post("/register")
def register():
    data = request.get_json(silent=True) or {}
    username = sanitize_text(data.get("username", ""), max_length=40)
    email = sanitize_text(data.get("email", ""), max_length=120).lower()
    password = data.get("password", "")

    if not username or len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters."}), 400
    if not _EMAIL_RE.match(email):
        return jsonify({"error": "Please provide a valid email address."}), 400
    if not isinstance(password, str) or len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400

    db = get_db()
    user_doc = {
        "username": username,
        "email": email,
        "password_hash": hash_password(password),
        "created_at": datetime.now(timezone.utc),
    }
    try:
        result = db.users.insert_one(user_doc)
    except DuplicateKeyError:
        return jsonify({"error": "An account with that email or username already exists."}), 409

    user_id = str(result.inserted_id)
    token = create_access_token(user_id=user_id, username=username, email=email)
    return (
        jsonify(
            {
                "message": "Account created successfully",
                "token": token,
                "user": {
                    "id": user_id,
                    "username": username,
                    "email": email,
                    "created_at": user_doc["created_at"].isoformat(),
                },
            }
        ),
        201,
    )


@auth_bp.post("/login")
def login():
    data = request.get_json(silent=True) or {}
    email = sanitize_text(data.get("email", ""), max_length=120).lower()
    password = data.get("password", "")

    if not email or not isinstance(password, str) or not password:
        return jsonify({"error": "Email and password are required."}), 400

    db = get_db()
    user = db.users.find_one({"email": email})
    if not user or not verify_password(password, user.get("password_hash", "")):
        return jsonify({"error": "Invalid email or password."}), 401

    user_id = str(user["_id"])
    token = create_access_token(
        user_id=user_id, username=user["username"], email=user["email"]
    )
    created_at = user.get("created_at")
    return jsonify(
        {
            "message": "Login successful",
            "token": token,
            "user": {
                "id": user_id,
                "username": user["username"],
                "email": user["email"],
                "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
            },
        }
    )


@auth_bp.post("/logout")
@jwt_required
def logout():
    # Stateless JWT logout: client discards token; endpoint confirms session termination.
    return jsonify({"message": "Logged out successfully"})


@auth_bp.get("/me")
@jwt_required
def me():
    return jsonify({"user": g.current_user})
