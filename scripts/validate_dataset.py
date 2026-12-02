"""Dataset validation script to verify parallel integrity, script compliance, and splits."""

import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import PROCESSED_DATASETS_DIR, RAW_DATASETS_DIR, SUPPORTED_LANGUAGES
from ml.data.dataset_builder import validate_pair


def validate_csv(path: Path, lang_code: str) -> dict:
    errors = []
    total = 0
    categories = set()
    seen_english = set()
    duplicate_count = 0

    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != ["English", "Target_Language", "Category"]:
            errors.append(f"Unexpected header in {path}: {reader.fieldnames}")
        for idx, row in enumerate(reader, start=2):
            total += 1
            eng = (row.get("English") or "").strip()
            tgt = (row.get("Target_Language") or "").strip()
            cat = (row.get("Category") or "").strip()
            categories.add(cat)
            if eng in seen_english:
                duplicate_count += 1
            seen_english.add(eng)
            valid, reason = validate_pair(eng, tgt, cat, lang_code)
            if not valid:
                errors.append(f"{path.name}:{idx} invalid ({reason}): {eng!r} -> {tgt!r}")

    return {
        "file": str(path),
        "total_rows": total,
        "unique_english": len(seen_english),
        "duplicates": duplicate_count,
        "categories_count": len(categories),
        "categories": sorted(categories),
        "error_count": len(errors),
        "errors_sample": errors[:10],
    }


def main() -> int:
    report = {"raw": {}, "processed": {}, "status": "ok"}
    has_error = False

    for lang_code in SUPPORTED_LANGUAGES:
        raw_path = RAW_DATASETS_DIR / f"en_{lang_code}_travel.csv"
        if raw_path.exists():
            res = validate_csv(raw_path, lang_code)
            report["raw"][lang_code] = res
            if res["error_count"] > 0:
                has_error = True

        proc_dir = PROCESSED_DATASETS_DIR / lang_code
        if proc_dir.exists():
            report["processed"][lang_code] = {}
            for split in ("train.csv", "validation.csv", "test.csv"):
                split_path = proc_dir / split
                if split_path.exists():
                    res = validate_csv(split_path, lang_code)
                    report["processed"][lang_code][split] = res
                    if res["error_count"] > 0:
                        has_error = True

    if has_error:
        report["status"] = "failed"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
