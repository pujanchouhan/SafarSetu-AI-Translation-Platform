"""Dataset preprocessing, validation, deduplication, and splitting pipeline for SafarSetu."""

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config.model_config import (
    DATASETS_DIR,
    PROCESSED_DATASETS_DIR,
    RAW_DATASETS_DIR,
    SUPPORTED_LANGUAGES,
)
from ml.preprocessing.text_cleaner import normalize_unicode

# Unicode script block ranges for Indic verification
INDIC_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),  # Devanagari
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "bn": (0x0980, 0x09FF),  # Bengali
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
}


def has_indic_script(text: str, lang_code: str) -> bool:
    """Return True if text contains characters from the expected Indic script block."""
    if lang_code not in INDIC_SCRIPT_RANGES:
        return any(ord(c) > 127 for c in text)
    lo, hi = INDIC_SCRIPT_RANGES[lang_code]
    return any(lo <= ord(c) <= hi for c in text)


def looks_like_english_only(text: str) -> bool:
    """Detect accidental English text placed inside the target translation column."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    ascii_letters = sum(1 for c in letters if ord(c) < 128)
    return (ascii_letters / len(letters)) > 0.5


def validate_pair(english: str, target: str, category: str, lang_code: str) -> Tuple[bool, str]:
    """Validate a single parallel sentence pair."""
    if not english or not target or not category:
        return False, "empty_field"
    if english.strip().lower() == target.strip().lower():
        return False, "identical_source_target"
    if looks_like_english_only(target):
        return False, "english_in_target"
    if not has_indic_script(target, lang_code):
        return False, "missing_indic_script"
    if len(english.split()) > 35 or len(target.split()) > 40:
        return False, "exceeds_max_length"
    return True, "ok"


def load_raw_corpus(lang_code: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load, normalize, validate, and deduplicate raw parallel corpus for a target language."""
    raw_file = RAW_DATASETS_DIR / f"en_{lang_code}_travel.csv"
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw corpus file not found: {raw_file}")

    rows: List[Dict[str, str]] = []
    rejected_counts: Dict[str, int] = {}

    with raw_file.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        expected = {"English", "Target_Language", "Category"}
        if not reader.fieldnames or not expected.issubset(set(reader.fieldnames)):
            raise ValueError(f"{raw_file} must have columns: English,Target_Language,Category")

        for row in reader:
            eng = normalize_unicode(row.get("English", ""))
            tgt = normalize_unicode(row.get("Target_Language", ""))
            cat = normalize_unicode(row.get("Category", ""))
            valid, reason = validate_pair(eng, tgt, cat, lang_code)
            if not valid:
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue
            rows.append({"English": eng, "Target_Language": tgt, "Category": cat})

    # Optional external AI4Bharat Samanantar / OPUS-100 / IN22-Conv extension files
    ext_dir = RAW_DATASETS_DIR / "external"
    for ext_name in (f"en_{lang_code}_ai4bharat.csv", f"en_{lang_code}_in22conv.csv"):
        ext_file = ext_dir / ext_name
        if ext_file.exists():
            with ext_file.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    eng = normalize_unicode(row.get("English", ""))
                    tgt = normalize_unicode(row.get("Target_Language", ""))
                    cat = normalize_unicode(row.get("Category", "General communication"))
                    valid, reason = validate_pair(eng, tgt, cat, lang_code)
                    if valid:
                        rows.append({"English": eng, "Target_Language": tgt, "Category": cat})
                    else:
                        rejected_counts[reason] = rejected_counts.get(reason, 0) + 1

    df = pd.DataFrame(rows)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["English", "Target_Language"]).reset_index(drop=True)
    # Also ensure unique English prompts (keep first clean translation per English sentence)
    df = df.drop_duplicates(subset=["English"]).reset_index(drop=True)
    rejected_counts["duplicates_removed"] = before_dedup - len(df)
    return df, rejected_counts


def split_and_save_dataset(
    lang_code: str = "hi",
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> Dict:
    """Process, validate, split (train/val/test), and persist parallel datasets."""
    df, rejected = load_raw_corpus(lang_code)
    if len(df) < 30:
        raise ValueError(f"Insufficient valid rows ({len(df)}) for language {lang_code}")

    # Stratify by Category where every category has >= 3 samples; fallback cleanly otherwise
    cat_counts = df["Category"].value_counts()
    stratify_col = df["Category"] if (cat_counts >= 5).all() else None

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        stratify=stratify_col,
    )
    adjusted_val_ratio = val_ratio / (1.0 - test_ratio)
    val_strat = (
        train_val_df["Category"]
        if stratify_col is not None and (train_val_df["Category"].value_counts() >= 2).all()
        else None
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_ratio,
        random_state=seed,
        stratify=val_strat,
    )

    lang_out_dir = PROCESSED_DATASETS_DIR / lang_code
    lang_out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(lang_out_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(lang_out_dir / "validation.csv", index=False, encoding="utf-8")
    test_df.to_csv(lang_out_dir / "test.csv", index=False, encoding="utf-8")

    # Also write top-level processed CSVs for primary language (Hindi) per spec
    if lang_code == "hi":
        PROCESSED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(PROCESSED_DATASETS_DIR / "train.csv", index=False, encoding="utf-8")
        val_df.to_csv(PROCESSED_DATASETS_DIR / "validation.csv", index=False, encoding="utf-8")
        test_df.to_csv(PROCESSED_DATASETS_DIR / "test.csv", index=False, encoding="utf-8")

    stats = {
        "language": lang_code,
        "language_name": SUPPORTED_LANGUAGES.get(lang_code, {}).get("name", lang_code),
        "total_verified_pairs": int(len(df)),
        "train_pairs": int(len(train_df)),
        "validation_pairs": int(len(val_df)),
        "test_pairs": int(len(test_df)),
        "categories": {str(k): int(v) for k, v in df["Category"].value_counts().items()},
        "rejected_records": rejected,
        "unicode_normalization": "NFC",
    }
    (lang_out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def build_all_available_datasets(seed: int = 42) -> Dict[str, Dict]:
    """Process every raw parallel dataset found in datasets/raw/."""
    summary: Dict[str, Dict] = {}
    for lang_code in SUPPORTED_LANGUAGES:
        raw_file = RAW_DATASETS_DIR / f"en_{lang_code}_travel.csv"
        if raw_file.exists():
            summary[lang_code] = split_and_save_dataset(lang_code=lang_code, seed=seed)

    PROCESSED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATASETS_DIR / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and split SafarSetu parallel datasets.")
    parser.add_argument("--lang", default="all", help="Language code (hi, pa, ...) or 'all'")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.lang == "all":
        res = build_all_available_datasets(seed=args.seed)
    else:
        res = {args.lang: split_and_save_dataset(lang_code=args.lang, seed=args.seed)}
    print(json.dumps(res, ensure_ascii=False, indent=2))
