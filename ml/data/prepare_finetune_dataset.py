"""Prepare verified, deduplicated travel-domain fine-tuning splits with zero test leakage."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import DATASETS_DIR, PROCESSED_DATASETS_DIR, RAW_DATASETS_DIR, SUPPORTED_LANGUAGES
from ml.data.dataset_builder import validate_pair
from ml.preprocessing.text_cleaner import normalize_unicode

FINETUNE_DATASETS_DIR = DATASETS_DIR / "finetune"


def _norm_key(text: str) -> str:
    return " ".join(normalize_unicode(text).lower().split())


def prepare_finetune_splits(
    lang_code: str = "hi",
    seed: int = 42,
    include_processed_travel: bool = True,
) -> Dict:
    """Build train/validation/test splits for Option A fine-tuning without test leakage.

    Combines:
    1. Curated domain corpus `datasets/raw/en_<lang>_travel_finetune.csv`
    2. `datasets/raw/phrasebook_multilingual.json` entries for `lang_code`
    3. Optionally non-General-communication travel rows from
       `datasets/processed/<lang>/train.csv` & `validation.csv` AND
       `datasets/raw/en_<lang>_travel.csv` (strictly excluding every row present in
       `datasets/processed/<lang>/test.csv` so general test evaluation stays 100% leak-free).
    """
    if lang_code not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {lang_code}")

    # 1. Load existing processed test set keys so NO test sentence ever leaks into fine-tuning train/val
    processed_test_path = PROCESSED_DATASETS_DIR / lang_code / "test.csv"
    held_out_processed_test_keys: Set[str] = set()
    if processed_test_path.exists():
        proc_test_df = pd.read_csv(processed_test_path)
        for eng in proc_test_df["English"].astype(str):
            held_out_processed_test_keys.add(_norm_key(eng))

    collected: List[Dict[str, str]] = []
    seen_eng: Set[str] = set()
    rejected: Dict[str, int] = {}

    def _try_add(eng_raw: str, tgt_raw: str, cat_raw: str, source_tag: str) -> None:
        eng = normalize_unicode(eng_raw)
        tgt = normalize_unicode(tgt_raw)
        cat = normalize_unicode(cat_raw or "Daily Communication")
        key = _norm_key(eng)
        if not key:
            return
        if key in held_out_processed_test_keys:
            rejected["excluded_processed_test_overlap"] = rejected.get("excluded_processed_test_overlap", 0) + 1
            return
        if key in seen_eng:
            rejected["duplicates_removed"] = rejected.get("duplicates_removed", 0) + 1
            return
        ok, reason = validate_pair(eng, tgt, cat, lang_code)
        if not ok:
            rejected[reason] = rejected.get(reason, 0) + 1
            return
        seen_eng.add(key)
        collected.append(
            {
                "English": eng,
                "Target_Language": tgt,
                "Category": cat,
                "Source": source_tag,
            }
        )

    # Priority A: New domain-focused fine-tuning CSV
    finetune_raw = RAW_DATASETS_DIR / f"en_{lang_code}_travel_finetune.csv"
    if finetune_raw.exists():
        with finetune_raw.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                _try_add(row.get("English", ""), row.get("Target_Language", ""), row.get("Category", ""), "travel_finetune_curated")

    # Priority B: Base travel CSV
    travel_raw = RAW_DATASETS_DIR / f"en_{lang_code}_travel.csv"
    if travel_raw.exists():
        with travel_raw.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                _try_add(row.get("English", ""), row.get("Target_Language", ""), row.get("Category", ""), f"raw_en_{lang_code}_travel")

    # Priority C: Multilingual phrasebook
    phrasebook_path = RAW_DATASETS_DIR / "phrasebook_multilingual.json"
    if phrasebook_path.exists():
        pb = json.loads(phrasebook_path.read_text(encoding="utf-8"))
        for entry in pb.get("phrases", []):
            trans = entry.get("translations", {}).get(lang_code)
            if trans and trans.get("text"):
                _try_add(entry.get("english", ""), trans["text"], entry.get("category", "Travel"), "phrasebook_multilingual")

    # Priority D: Clean travel-domain replay rows from processed train/validation (exclude General communication)
    if include_processed_travel:
        for split_name in ("train.csv", "validation.csv"):
            split_path = PROCESSED_DATASETS_DIR / lang_code / split_name
            if split_path.exists():
                df_split = pd.read_csv(split_path)
                for _, row in df_split.iterrows():
                    cat = str(row.get("Category", ""))
                    eng = str(row.get("English", ""))
                    if cat != "General communication" or len(eng.split()) <= 6:
                        _try_add(eng, str(row.get("Target_Language", "")), cat, f"processed_{split_name}")

    df = pd.DataFrame(collected)
    if len(df) < 30:
        raise RuntimeError(f"Insufficient valid rows ({len(df)}) for fine-tuning splits.")

    # Stratified split where categories with >=3 rows stratify cleanly; rare categories fallback cleanly
    cat_counts = df["Category"].value_counts()
    strat_col = df["Category"].where(df["Category"].map(cat_counts) >= 5, other="Other")
    try:
        train_df, temp_df = train_test_split(
            df, test_size=0.22, random_state=seed, stratify=strat_col
        )
        temp_counts = temp_df["Category"].value_counts()
        temp_strat = temp_df["Category"].where(temp_df["Category"].map(temp_counts) >= 2, other="Other")
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=seed, stratify=temp_strat
        )
    except ValueError:
        train_df, temp_df = train_test_split(df, test_size=0.22, random_state=seed)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed)

    out_dir = FINETUNE_DATASETS_DIR / lang_code
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["English", "Target_Language", "Category"]
    train_df[cols].to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    val_df[cols].to_csv(out_dir / "validation.csv", index=False, encoding="utf-8")
    test_df[cols].to_csv(out_dir / "test.csv", index=False, encoding="utf-8")

    # Verify zero overlap between train/val and BOTH finetune test and processed test
    tr_val_keys = {_norm_key(x) for x in pd.concat([train_df, val_df])["English"].astype(str)}
    ft_test_keys = {_norm_key(x) for x in test_df["English"].astype(str)}
    assert len(tr_val_keys & ft_test_keys) == 0, "Finetune train/val overlapped with finetune test!"
    assert len(tr_val_keys & held_out_processed_test_keys) == 0, "Finetune train/val overlapped with processed test!"

    stats = {
        "language": lang_code,
        "language_name": SUPPORTED_LANGUAGES[lang_code]["name"],
        "total_verified_pairs": int(len(df)),
        "train_pairs": int(len(train_df)),
        "validation_pairs": int(len(val_df)),
        "test_pairs": int(len(test_df)),
        "zero_overlap_with_finetune_test": True,
        "zero_overlap_with_processed_test": True,
        "categories": {str(k): int(v) for k, v in df["Category"].value_counts().items()},
        "sources": {str(k): int(v) for k, v in df["Source"].value_counts().items()},
        "rejected_records": rejected,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SafarSetu fine-tuning datasets.")
    parser.add_argument("--lang", default="hi")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = prepare_finetune_splits(lang_code=args.lang, seed=args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
