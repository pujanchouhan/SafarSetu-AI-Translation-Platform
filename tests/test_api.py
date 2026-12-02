"""Automated end-to-end tests for Flask REST APIs, Auth, MongoDB, History, Favorites & Analytics."""

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import create_app


@pytest.fixture()
def client():
    app = create_app(force_mock_db=True)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health_and_languages(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "healthy"
    assert "database_mode" in body

    langs_res = client.get("/api/languages")
    assert langs_res.status_code == 200
    langs = langs_res.get_json()["languages"]
    assert len(langs) == 6
    codes = {l["code"] for l in langs}
    assert codes == {"hi", "pa", "bn", "ta", "te", "mr"}


def test_auth_protected_history_and_favorites(client):
    # Unauthenticated history should return 401
    assert client.get("/api/history").status_code == 401

    reg = client.post(
        "/api/auth/register",
        json={"username": "tester01", "email": "tester01@safarsetu.in", "password": "secret123"},
    )
    assert reg.status_code == 201
    token = reg.get_json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Me endpoint
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.get_json()["user"]["username"] == "tester01"

    # Login endpoint
    login = client.post(
        "/api/auth/login",
        json={"email": "tester01@safarsetu.in", "password": "secret123"},
    )
    assert login.status_code == 200

    # Translate & verify auto-save to history
    tr = client.post(
        "/api/translate",
        headers=headers,
        json={"text": "Where is the railway station?", "target_language": "hi", "model": "auto"},
    )
    assert tr.status_code == 200
    tr_data = tr.get_json()
    assert tr_data["success"] is True
    assert tr_data["translated_text"]

    # History CRUD
    hist = client.get("/api/history", headers=headers)
    assert hist.status_code == 200
    items = hist.get_json()["items"]
    assert len(items) >= 1
    rec_id = items[0]["id"]

    del_res = client.delete(f"/api/history/{rec_id}", headers=headers)
    assert del_res.status_code == 200

    # Favorites CRUD
    fav = client.post(
        "/api/favorites",
        headers=headers,
        json={
            "phrase": "Please help me",
            "translated_text": "कृपया मेरी मदद कीजिए",
            "category": "Basic Greetings",
            "language": "hi",
        },
    )
    assert fav.status_code == 201
    fav_id = fav.get_json()["item"]["id"]
    assert client.get("/api/favorites", headers=headers).get_json()["total"] == 1
    assert client.delete(f"/api/favorites/{fav_id}", headers=headers).status_code == 200


def test_phrasebook_emergency_voice_and_analytics(client):
    pb = client.get("/api/phrasebook?category=Medical&language=hi")
    assert pb.status_code == 200
    assert pb.get_json()["total"] > 0

    em = client.get("/api/emergency?language=ta")
    assert em.status_code == 200
    assert len(em.get_json()["groups"]) == 6

    voice = client.post(
        "/api/voice/transcribe",
        json={"transcript": "Where is the nearest hospital?", "target_language": "bn"},
    )
    assert voice.status_code == 200
    assert voice.get_json()["translation"]["success"] is True
    assert voice.get_json()["translation"]["translated_text"]

    # High-OOV phrase matching phrasebook should trigger phrasebook fallback
    oov_fallback = client.post(
        "/api/translate",
        json={"text": "I have a food allergy to nuts", "target_language": "bn", "model": "auto"},
    )
    assert oov_fallback.status_code == 200
    assert oov_fallback.get_json()["success"] is True

    analytics = client.get("/api/analytics?language=hi")
    assert analytics.status_code == 200
    assert "architectures" in analytics.get_json()

    model_status = client.get("/api/model/status")
    assert model_status.status_code == 200


def test_translation_ten_scenarios_and_validation(client):
    valid_sentences = [
        "Hello.",
        "How are you?",
        "Where is the railway station?",
        "I need medical help.",
        "Where is the nearest hospital?",
        "I want to book a hotel.",
        "Please help me find the airport.",
        "Quantum chromodynamics governs quark confinement in hadronic matter.",
    ]
    for sentence in valid_sentences:
        res = client.post(
            "/api/translate",
            json={"text": sentence, "target_language": "hi", "model": "bahdanau"},
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["success"] is True
        assert body["translated_text"].strip() != ""

    # Empty input and symbol-only input must return clean 400 validation errors
    empty_res = client.post("/api/translate", json={"text": "   ", "target_language": "hi"})
    assert empty_res.status_code == 400

    sym_res = client.post("/api/translate", json={"text": "!!! @@@ ###", "target_language": "hi"})
    assert sym_res.status_code == 400
    assert len(sym_res.get_json().get("suggestions", [])) > 0
