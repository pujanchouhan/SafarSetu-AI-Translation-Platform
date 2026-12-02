"""Analytics service aggregating real training logs, SacreBLEU metrics, and MongoDB usage stats."""

import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

from backend.config import Config
from backend.database.mongo import get_db, get_db_status
from backend.services.phrasebook_service import phrasebook_service
from ml.config.model_config import AVAILABLE_ARCHITECTURES, SUPPORTED_LANGUAGES


def _read_json(path) -> Optional[Dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def get_model_analytics(target_lang: str = "hi") -> Dict:
    """Return real training curves, SacreBLEU evaluations, attention samples, and dataset stats."""
    dataset_stats_all = _read_json(Config.DATASETS_DIR / "processed" / "dataset_stats.json") or {}
    lang_dataset_stats = dataset_stats_all.get(target_lang)

    lang_ckpt_dir = Config.MODEL_CHECKPOINT_DIR / target_lang
    comparison = _read_json(lang_ckpt_dir / "comparison.json")

    architectures: Dict[str, Dict] = {}
    sample_translations: List[Dict] = []
    any_trained = False

    for arch in AVAILABLE_ARCHITECTURES:
        arch_dir = lang_ckpt_dir / arch
        meta = _read_json(arch_dir / "training_metadata.json")
        history = _read_json(arch_dir / "history.json")
        evaluation = _read_json(arch_dir / "evaluation.json")

        trained = meta is not None and (arch_dir / "model.weights.h5").exists()
        if trained:
            any_trained = True

        # Build epoch-series for Recharts
        epochs_series = []
        if history and "loss" in history:
            loss_arr = history.get("loss", [])
            val_loss_arr = history.get("val_loss", [])
            acc_arr = history.get("masked_token_accuracy", [])
            val_acc_arr = history.get("val_masked_token_accuracy", [])
            for idx in range(len(loss_arr)):
                epochs_series.append(
                    {
                        "epoch": idx + 1,
                        "loss": round(float(loss_arr[idx]), 4),
                        "val_loss": round(float(val_loss_arr[idx]), 4) if idx < len(val_loss_arr) else None,
                        "accuracy": round(float(acc_arr[idx]), 4) if idx < len(acc_arr) else None,
                        "val_accuracy": round(float(val_acc_arr[idx]), 4) if idx < len(val_acc_arr) else None,
                    }
                )

        architectures[arch] = {
            "trained": trained,
            "metadata": meta,
            "epochs_series": epochs_series,
            "evaluation": {
                k: v
                for k, v in (evaluation or {}).items()
                if k != "sample_translations"
            }
            if evaluation
            else None,
            "sample_translations": (evaluation or {}).get("sample_translations", []),
        }

        if arch == "bahdanau" and evaluation and evaluation.get("sample_translations"):
            sample_translations = evaluation["sample_translations"]
        elif not sample_translations and evaluation and evaluation.get("sample_translations"):
            sample_translations = evaluation["sample_translations"]

    # Build paired Bahdanau vs Luong attention comparison on matching test sentences
    bahdanau_samples = {
        s["english"]: s
        for s in architectures.get("bahdanau", {}).get("sample_translations", [])
    }
    luong_samples = {
        s["english"]: s
        for s in architectures.get("luong", {}).get("sample_translations", [])
    }
    attention_comparison = []
    for eng, b_sample in bahdanau_samples.items():
        if eng in luong_samples:
            attention_comparison.append(
                {
                    "english": eng,
                    "reference": b_sample["reference"],
                    "category": b_sample["category"],
                    "bahdanau": b_sample,
                    "luong": luong_samples[eng],
                }
            )

    return {
        "language": target_lang,
        "language_name": SUPPORTED_LANGUAGES.get(target_lang, {}).get("name", target_lang),
        "trained_available": any_trained,
        "dataset_stats": lang_dataset_stats,
        "all_dataset_stats": dataset_stats_all,
        "comparison": comparison,
        "architectures": architectures,
        "sample_translations": sample_translations,
        "attention_comparison": attention_comparison,
    }


def get_dashboard_stats(user_id: Optional[str] = None) -> Dict:
    """Compute live dashboard statistics from MongoDB translation_history and favorites."""
    db = get_db()

    query = {"user_id": user_id} if user_id else {}
    total_translations = db.translation_history.count_documents(query)
    saved_favorites = db.favorites.count_documents(query) if user_id else db.favorites.count_documents({})

    # Language breakdown aggregation
    pipeline = [
        {"$match": query},
        {"$group": {"_id": "$target_language", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    lang_rows = list(db.translation_history.aggregate(pipeline))
    language_usage = [
        {
            "code": row["_id"],
            "name": SUPPORTED_LANGUAGES.get(row["_id"], {}).get("name", row["_id"]),
            "count": row["count"],
        }
        for row in lang_rows
    ]

    # Recent translations
    recent_cursor = (
        db.translation_history.find(query)
        .sort("created_at", -1)
        .limit(8)
    )
    recent_translations = []
    for doc in recent_cursor:
        created = doc.get("created_at")
        recent_translations.append(
            {
                "id": str(doc["_id"]),
                "source_text": doc.get("source_text", ""),
                "translated_text": doc.get("translated_text", ""),
                "source_language": doc.get("source_language", "en"),
                "target_language": doc.get("target_language", "hi"),
                "model_name": doc.get("model_name", ""),
                "created_at": created.isoformat() if isinstance(created, datetime) else str(created),
            }
        )

    # Daily activity grouped by date string
    all_docs = list(db.translation_history.find(query, {"created_at": 1}).sort("created_at", 1))
    day_counts: Dict[str, int] = {}
    for doc in all_docs:
        dt = doc.get("created_at")
        if isinstance(dt, datetime):
            key = dt.strftime("%Y-%m-%d")
        else:
            key = str(dt)[:10]
        day_counts[key] = day_counts.get(key, 0) + 1

    if not day_counts:
        today_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        day_counts[today_key] = 0

    activity_series = [{"date": d, "translations": c} for d, c in sorted(day_counts.items())[-14:]]

    return {
        "total_translations": total_translations,
        "supported_languages_count": len(SUPPORTED_LANGUAGES),
        "saved_phrases_count": saved_favorites,
        "phrasebook_total_count": len(phrasebook_service.list_phrases()),
        "recent_activity_count": len(recent_translations),
        "language_usage": language_usage,
        "activity_series": activity_series,
        "recent_translations": recent_translations,
        "database": get_db_status(),
    }
