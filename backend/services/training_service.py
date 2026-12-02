"""Background NMT training job manager so long training runs asynchronously without blocking HTTP."""

from datetime import datetime, timezone
import json
import threading
from typing import Dict, List, Optional
import uuid

from backend.config import Config
from backend.services.nmt_service import nmt_service
from ml.config.model_config import AVAILABLE_ARCHITECTURES, NMTConfig, SUPPORTED_LANGUAGES
from ml.evaluation.evaluate import evaluate_all_models
from ml.training.train import train_model


class TrainingJobManager:
    """Manages asynchronous background TensorFlow training & evaluation jobs."""

    def __init__(self):
        self._jobs: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        self._active_thread: Optional[threading.Thread] = None

    def has_running_job(self) -> bool:
        with self._lock:
            return any(j["status"] in ("queued", "running") for j in self._jobs.values())

    def start_job(
        self,
        target_lang: str,
        architecture: str,
        epochs: int = 30,
        batch_size: int = 32,
        embedding_dim: int = 128,
        units: int = 192,
        learning_rate: float = 0.0015,
    ) -> Dict:
        if target_lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported target language: {target_lang}")
        if architecture not in AVAILABLE_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture}")

        train_csv = Config.DATASETS_DIR / "processed" / target_lang / "train.csv"
        if not train_csv.exists():
            raise FileNotFoundError(
                f"Processed training split missing for {target_lang}. Run dataset builder first."
            )

        with self._lock:
            if any(j["status"] in ("queued", "running") for j in self._jobs.values()):
                raise RuntimeError("Another training job is already running. Wait for it to finish.")

            job_id = uuid.uuid4().hex[:10]
            job = {
                "job_id": job_id,
                "target_language": target_lang,
                "language_name": SUPPORTED_LANGUAGES[target_lang]["name"],
                "architecture": architecture,
                "status": "queued",
                "hyperparameters": {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "embedding_dim": embedding_dim,
                    "encoder_units": units,
                    "decoder_units": units,
                    "learning_rate": learning_rate,
                },
                "current_epoch": 0,
                "total_epochs": epochs,
                "progress_pct": 0.0,
                "latest_metrics": {},
                "epoch_history": [],
                "result": None,
                "error": None,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "started_at": None,
                "completed_at": None,
            }
            self._jobs[job_id] = job

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id,),
            daemon=True,
            name=f"nmt-train-{job_id}",
        )
        self._active_thread = worker
        worker.start()
        return self.get_job(job_id)

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "running"
            job["started_at"] = datetime.now(timezone.utc).isoformat()
            hp = job["hyperparameters"]
            cfg = NMTConfig(
                target_lang=job["target_language"],
                architecture=job["architecture"],
                epochs=int(hp["epochs"]),
                batch_size=int(hp["batch_size"]),
                embedding_dim=int(hp["embedding_dim"]),
                encoder_units=int(hp["encoder_units"]),
                decoder_units=int(hp["decoder_units"]),
                learning_rate=float(hp["learning_rate"]),
            )

        def on_epoch(epoch_num: int, total_epochs: int, logs: Dict[str, float]) -> None:
            with self._lock:
                j = self._jobs[job_id]
                j["current_epoch"] = epoch_num
                j["total_epochs"] = total_epochs
                j["progress_pct"] = round((epoch_num / max(total_epochs, 1)) * 100.0, 1)
                j["latest_metrics"] = logs
                j["epoch_history"].append({"epoch": epoch_num, **logs})

        try:
            metadata = train_model(cfg, progress_callback=on_epoch)
            comparison = evaluate_all_models(cfg.target_lang)
            nmt_service.clear_cache()

            with self._lock:
                j = self._jobs[job_id]
                j["status"] = "completed"
                j["progress_pct"] = 100.0
                j["completed_at"] = datetime.now(timezone.utc).isoformat()
                j["result"] = {
                    "metadata": metadata,
                    "evaluation": comparison.get("models", {}).get(cfg.architecture),
                }
        except Exception as exc:
            with self._lock:
                j = self._jobs[job_id]
                j["status"] = "failed"
                j["error"] = str(exc)
                j["completed_at"] = datetime.now(timezone.utc).isoformat()

    def list_jobs(self) -> List[Dict]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda x: x["created_at"], reverse=True)

    def get_job(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None


training_job_manager = TrainingJobManager()


def list_all_experiments() -> List[Dict]:
    """Collect saved comparison metrics across all languages for the training dashboard."""
    rows: List[Dict] = []
    for code, meta in SUPPORTED_LANGUAGES.items():
        comp_path = Config.MODEL_CHECKPOINT_DIR / code / "comparison.json"
        if not comp_path.exists():
            continue
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        for arch, metrics in comp.get("models", {}).items():
            rows.append(
                {
                    "language": code,
                    "language_name": meta["name"],
                    "architecture": arch,
                    **metrics,
                }
            )
    return rows
