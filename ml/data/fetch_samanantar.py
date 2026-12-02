"""Fetch and filter genuine parallel corpora from AI4Bharat Samanantar (CC-BY-NC-4.0)
and Helsinki-NLP OPUS-100 Parquet shards, plus export curated multilingual phrasebook entries.
"""

import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import RAW_DATASETS_DIR, SUPPORTED_LANGUAGES
from ml.data.dataset_builder import validate_pair
from ml.preprocessing.text_cleaner import normalize_unicode

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

_TRAVEL_CONV_HINTS = (
    "where", "when", "how", "what", "who", "please", "help", "need", "want",
    "hospital", "doctor", "police", "station", "train", "bus", "taxi", "road",
    "water", "food", "hotel", "room", "money", "price", "market", "home",
    "city", "india", "village", "school", "work", "time", "day", "night",
    "today", "tomorrow", "thank", "sorry", "name", "friend", "family", "child",
    "safe", "lost", "phone", "call", "go", "come", "take", "give", "left", "right",
)

_NOISY_RE = re.compile(
    r"https?://|www\.|<[^>]+>|\[|\]|\{|\}|\d{4,}|[_=*#@]|\\n|\.xml|\.desktop|\.kgm|plugin|toolbar|ctrl\+|alt\+"
)


def _is_clean_short_pair(eng: str, tgt: str, lang_code: str) -> bool:
    if not eng or not tgt:
        return False
    low_eng = eng.lower()
    if _NOISY_RE.search(low_eng) or _NOISY_RE.search(tgt):
        return False
    eng_words = eng.split()
    tgt_words = tgt.split()
    if not (3 <= len(eng_words) <= 11 and 3 <= len(tgt_words) <= 14):
        return False
    if sum(1 for c in eng if c.isdigit()) > 2:
        return False
    if not eng[0].isalpha():
        return False
    # Reject UI-style CamelCase or ALLCAPS tokens
    if any(len(w) > 1 and w.isupper() for w in eng_words):
        return False
    valid, _ = validate_pair(eng, tgt, "General communication", lang_code)
    return valid


def _categorize_english(eng: str) -> str:
    low = eng.lower()
    if any(w in low for w in ("doctor", "hospital", "medicine", "sick", "fever", "pain", "health")):
        return "Medical"
    if any(w in low for w in ("police", "theft", "stolen", "complaint", "crime", "court")):
        return "Police"
    if any(w in low for w in ("emergency", "accident", "fire", "ambulance", "rescue", "danger")):
        return "Emergencies"
    if any(w in low for w in ("train", "bus", "station", "airport", "taxi", "ticket", "flight", "car")):
        return "Transportation"
    if any(w in low for w in ("hotel", "room", "bed", "check-in", "key", "stay")):
        return "Hotels"
    if any(w in low for w in ("food", "water", "tea", "coffee", "eat", "rice", "meal", "restaurant")):
        return "Restaurants"
    if any(w in low for w in ("left", "right", "straight", "road", "street", "distance", "map", "near")):
        return "Directions"
    if any(w in low for w in ("price", "cost", "buy", "shop", "market", "money", "rupees")):
        return "Shopping"
    if any(w in low for w in ("hello", "morning", "night", "thank", "welcome", "sorry", "meet")):
        return "Greetings"
    return "General communication"


def export_phrasebook_to_raw_csvs() -> Dict[str, int]:
    """Ensure every supported language has a base travel CSV seeded from verified phrasebook pairs."""
    pb_path = RAW_DATASETS_DIR / "phrasebook_multilingual.json"
    if not pb_path.exists():
        return {}
    data = json.loads(pb_path.read_text(encoding="utf-8"))
    phrases = data.get("phrases", [])
    counts: Dict[str, int] = {}

    for lang_code in SUPPORTED_LANGUAGES:
        target_csv = RAW_DATASETS_DIR / f"en_{lang_code}_travel.csv"
        existing_eng: Set[str] = set()
        existing_rows: List[Dict[str, str]] = []

        if target_csv.exists():
            with target_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    existing_eng.add(row["English"].strip().lower())
                    existing_rows.append(row)

        added = 0
        for item in phrases:
            trans = item.get("translations", {}).get(lang_code)
            if not trans:
                continue
            eng = normalize_unicode(item["english"])
            tgt = normalize_unicode(trans["text"])
            cat = item.get("category", "General communication")
            if cat == "Basic Greetings":
                cat = "Greetings"
            elif cat == "Food":
                cat = "Restaurants"
            elif cat == "Emergency":
                cat = "Emergencies"

            if eng.lower() in existing_eng:
                continue
            valid, _ = validate_pair(eng, tgt, cat, lang_code)
            if valid:
                existing_rows.append({"English": eng, "Target_Language": tgt, "Category": cat})
                existing_eng.add(eng.lower())
                added += 1

        if added > 0 or not target_csv.exists():
            with target_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["English", "Target_Language", "Category"])
                writer.writeheader()
                writer.writerows(existing_rows)

        counts[lang_code] = len(existing_rows)
    return counts


def fetch_opus100_parquet_for_language(lang_code: str, target_rows: int = 700) -> int:
    """Download lightweight Helsinki-NLP/opus-100 Parquet shards directly without API rate limits."""
    config_map = {
        "pa": ("en-pa", ["train-00000-of-00001.parquet", "validation-00000-of-00001.parquet"]),
        "mr": ("en-mr", ["train-00000-of-00001.parquet", "validation-00000-of-00001.parquet"]),
        "bn": ("bn-en", ["validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]),
        "hi": ("en-hi", ["validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]),
        "ta": ("en-ta", ["validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]),
        "te": ("en-te", ["validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]),
    }
    if lang_code not in config_map:
        return 0

    cfg, files = config_map[lang_code]
    ext_dir = RAW_DATASETS_DIR / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)
    out_csv = ext_dir / f"en_{lang_code}_ai4bharat.csv"

    collected: List[Dict[str, str]] = []
    seen_eng: Set[str] = set()

    for fname in files:
        if len(collected) >= target_rows:
            break
        url = f"https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/main/{cfg}/{fname}"
        resp = requests.get(url, timeout=60)
        if resp.status_code != 200:
            continue
        df = pd.read_parquet(io.BytesIO(resp.content))
        for item in df["translation"]:
            if not isinstance(item, dict):
                continue
            eng = normalize_unicode(str(item.get("en", "")))
            tgt = normalize_unicode(str(item.get(lang_code, "")))
            key = eng.lower()
            if key in seen_eng:
                continue
            if not _is_clean_short_pair(eng, tgt, lang_code):
                continue
            seen_eng.add(key)
            collected.append(
                {
                    "English": eng,
                    "Target_Language": tgt,
                    "Category": _categorize_english(eng),
                }
            )
            if len(collected) >= target_rows:
                break

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["English", "Target_Language", "Category"])
        writer.writeheader()
        writer.writerows(collected)
    return len(collected)


def fetch_samanantar_for_language(
    lang_code: str,
    target_rows: int = 750,
    max_pages: int = 40,
) -> int:
    """Fetch clean short parallel sentences from ai4bharat/samanantar (CC-BY-NC-4.0)."""
    ext_dir = RAW_DATASETS_DIR / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)
    out_csv = ext_dir / f"en_{lang_code}_ai4bharat.csv"

    collected: List[Dict[str, str]] = []
    seen_eng: Set[str] = set()
    offsets = [page * 400 for page in range(max_pages)]

    for offset in offsets:
        if len(collected) >= target_rows:
            break
        rows = []
        for attempt in range(3):
            try:
                resp = requests.get(
                    HF_ROWS_URL,
                    params={
                        "dataset": "ai4bharat/samanantar",
                        "config": lang_code,
                        "split": "train",
                        "offset": offset,
                        "length": 100,
                    },
                    timeout=20,
                )
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    break
                rows = resp.json().get("rows", [])
                time.sleep(0.25)
                break
            except requests.RequestException:
                time.sleep(1.0)
        if not rows:
            continue

        for entry in rows:
            row = entry.get("row", {})
            eng = normalize_unicode(row.get("src", ""))
            tgt = normalize_unicode(row.get("tgt", ""))
            key = eng.lower()
            if key in seen_eng:
                continue
            if not _is_clean_short_pair(eng, tgt, lang_code):
                continue

            is_domain = any(h in key.split() for h in _TRAVEL_CONV_HINTS)
            if not is_domain and len(collected) > int(target_rows * 0.75):
                continue

            seen_eng.add(key)
            collected.append(
                {
                    "English": eng,
                    "Target_Language": tgt,
                    "Category": _categorize_english(eng),
                }
            )
            if len(collected) >= target_rows:
                break

    if collected:
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["English", "Target_Language", "Category"])
            writer.writeheader()
            writer.writerows(collected)
    return len(collected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch clean public Indic parallel corpora and seed travel CSVs."
    )
    parser.add_argument("--lang", default="all", help="Language code or 'all'")
    parser.add_argument("--source", default="auto", choices=["auto", "samanantar", "opus100"])
    parser.add_argument("--target-rows", type=int, default=750)
    args = parser.parse_args()

    seeded = export_phrasebook_to_raw_csvs()
    print("Base travel CSV counts:", json.dumps(seeded))

    langs = list(SUPPORTED_LANGUAGES.keys()) if args.lang == "all" else [args.lang]
    fetched_counts = {}
    for code in langs:
        if args.source == "opus100":
            count = fetch_opus100_parquet_for_language(code, target_rows=args.target_rows)
        elif args.source == "samanantar":
            count = fetch_samanantar_for_language(code, target_rows=args.target_rows)
        else:
            count = fetch_samanantar_for_language(code, target_rows=args.target_rows)
            if count < 200:
                count = fetch_opus100_parquet_for_language(code, target_rows=args.target_rows)
        fetched_counts[code] = count
        print(f"Fetched {count} clean parallel pairs for {code}")

    print("Summary:", json.dumps(fetched_counts, indent=2))
