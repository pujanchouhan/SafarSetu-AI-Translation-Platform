"""Automated tests for background training jobs, Whisper audio upload validation, DB status, and analytics."""

import io
import struct
import sys
import wave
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


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


def test_health_reports_database_persistence_and_whisper_status(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert "database" in data
    assert data["database"]["is_persistent"] is False
    assert data["database"]["storage_type"] == "temporary"
    assert "storage_label" in data["database"]

    assert "whisper" in data
    assert data["whisper"]["engine"] == "faster-whisper"
    assert data["whisper"]["requires_api_key"] is False

    voice_status = client.get("/api/voice/status")
    assert voice_status.status_code == 200
    assert voice_status.get_json()["installed"] is True


def test_whisper_audio_validation_rejects_bad_format_and_empty_file(client):
    bad_ext = client.post(
        "/api/voice/transcribe",
        data={"audio": (io.BytesIO(b"not audio"), "bad.txt"), "target_language": "hi"},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert "Unsupported audio format" in bad_ext.get_json()["error"]

    empty_wav = client.post(
        "/api/voice/transcribe",
        data={"audio": (io.BytesIO(b""), "empty.wav"), "target_language": "hi"},
        content_type="multipart/form-data",
    )
    assert empty_wav.status_code == 400
    assert "empty" in empty_wav.get_json()["error"].lower()


def test_training_jobs_and_experiments_endpoints(client):
    exp_res = client.get("/api/training/experiments")
    assert exp_res.status_code == 200
    assert "experiments" in exp_res.get_json()

    jobs_res = client.get("/api/training/jobs")
    assert jobs_res.status_code == 200
    assert "jobs" in jobs_res.get_json()

    # Invalid architecture should return 400
    bad_job = client.post(
        "/api/training/jobs",
        json={"target_language": "hi", "architecture": "transformer_invalid"},
    )
    assert bad_job.status_code == 400


def test_analytics_returns_attention_comparison(client):
    res = client.get("/api/analytics?language=hi")
    assert res.status_code == 200
    body = res.get_json()
    assert "attention_comparison" in body
    assert "comparison" in body


def test_production_refuses_silent_mongomock_fallback(monkeypatch):
    from pymongo.errors import ServerSelectionTimeoutError
    from backend.config import Config
    from backend.database import mongo

    def fake_ping_fail(*args, **kwargs):
        raise ServerSelectionTimeoutError("connection timed out")

    monkeypatch.setattr(Config, "FLASK_ENV", "production")
    monkeypatch.setattr(Config, "ALLOW_MONGOMOCK_FALLBACK", True)
    monkeypatch.setattr(Config, "MONGO_URI", "mongodb://127.0.0.1:27999/")

    class _FailingClient:
        def __init__(self, *args, **kwargs):
            self.admin = self

        def command(self, *args, **kwargs):
            raise ServerSelectionTimeoutError("connection timed out")

    monkeypatch.setattr(mongo, "MongoClient", _FailingClient)

    import pytest
    with pytest.raises(RuntimeError, match="production mode"):
        mongo.init_db(force_mock=False)

    # Restore in-memory test db so subsequent tests remain isolated cleanly
    mongo.init_db(force_mock=True)


def test_finetune_dry_run_and_overwrite_guard():
    import pytest
    from ml.config.model_config import CHECKPOINTS_DIR
    from ml.training.finetune import dry_run_finetune, prepare_finetune_plan

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        prepare_finetune_plan(
            target_lang="hi",
            architecture="bahdanau",
            output_dir=CHECKPOINTS_DIR / "hi" / "bahdanau",
        )

    hi_dry = dry_run_finetune(target_lang="hi", architecture="bahdanau", extend_vocab=True)
    assert hi_dry["status"] == "dry_run_ok"
    assert hi_dry["plan"]["init_mode"] == "warm_start_extend_vocab"
    assert hi_dry["weight_transfer"]["transferred_src_embeddings"] == hi_dry["plan"]["vocab"]["base_src_vocab_size"]
    assert hi_dry["smoke_forward"]["logits_shape"][-1] == hi_dry["plan"]["vocab"]["new_tgt_vocab_size"]

    ta_dry = dry_run_finetune(target_lang="ta", architecture="bahdanau", extend_vocab=True)
    assert ta_dry["status"] == "dry_run_ok"
    assert ta_dry["plan"]["init_mode"] == "warm_start_extend_vocab"
    assert ta_dry["weight_transfer"]["transferred_src_embeddings"] == ta_dry["plan"]["vocab"]["base_src_vocab_size"]


def test_gated_finetuned_backend_and_fallback(client, monkeypatch):
    from backend.config import Config
    from backend.services.nmt_service import nmt_service

    # 1. With passed fine-tuned checkpoint and USE_FINETUNED_MODELS=True, auto/bahdanau picks finetuned
    monkeypatch.setattr(Config, "USE_FINETUNED_MODELS", True)
    nmt_service.clear_cache()

    res_auto = client.post(
        "/api/translate",
        json={"text": "This fabric is very soft.", "target_language": "hi", "model": "bahdanau"},
    )
    assert res_auto.status_code == 200
    body_auto = res_auto.get_json()
    assert body_auto["checkpoint_variant"] == "finetuned"
    assert "Fine-Tuned" in body_auto["translation_source"]

    # 2. Explicit bahdanau_original forces original baseline checkpoint
    res_orig = client.post(
        "/api/translate",
        json={"text": "This fabric is very soft.", "target_language": "hi", "model": "bahdanau_original"},
    )
    assert res_orig.status_code == 200
    assert res_orig.get_json()["checkpoint_variant"] == "original"

    # 3. Runtime fallback: if finetuned fails to load/run, service falls back transparently to original
    def _broken_translator(target_lang, architecture, variant="original"):
        if variant == "finetuned":
            raise RuntimeError("simulated corrupt finetuned weights")
        return nmt_service.__class__._get_translator(nmt_service, target_lang, architecture, variant="original")

    monkeypatch.setattr(nmt_service, "_get_translator", _broken_translator)
    res_fallback = client.post(
        "/api/translate",
        json={"text": "This fabric is very soft.", "target_language": "hi", "model": "bahdanau"},
    )
    assert res_fallback.status_code == 200
    assert res_fallback.get_json()["checkpoint_variant"] == "original"

    # 4. Status endpoint exposes finetuned availability & comparison metrics
    status_res = client.get("/api/model/status")
    assert status_res.status_code == 200
    hi_bahdanau_status = status_res.get_json()["languages"]["hi"]["bahdanau"]
    assert hi_bahdanau_status["finetuned_available"] is True
    assert hi_bahdanau_status["finetuned_active"] is True
    assert hi_bahdanau_status["finetuned_comparison"]["passed_evaluation"] is True

    nmt_service.clear_cache()
