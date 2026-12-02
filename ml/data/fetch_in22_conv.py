"""Authenticated loader and preprocessor for the gated AI4Bharat IN22-Conv dataset.

Uses official Hugging Face CLI / huggingface_hub credentials (never hardcoded tokens).
Handles HTTP 401/403/pending-approval, missing language pairs, network errors, and
atomic writes safely, falling back to Samanantar and OPUS-100 if access is unavailable.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

# Avoid hf_xet hangs on Windows networks
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import RAW_DATASETS_DIR, SUPPORTED_LANGUAGES
from ml.data.dataset_builder import validate_pair
from ml.data.fetch_samanantar import _categorize_english
from ml.preprocessing.text_cleaner import normalize_unicode

IN22_CONV_DATASET_ID = "ai4bharat/IN22-Conv"
IN22_CONV_URL = "https://huggingface.co/datasets/ai4bharat/IN22-Conv"

# Standard FLORES-200 / IN22 script codes used by AI4Bharat IN22-Conv
SAFARSETU_TO_IN22_COL = {
    "hi": "hin_Deva",
    "pa": "pan_Guru",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
}


def check_hf_authentication() -> Dict:
    """Verify Hugging Face authentication via official cached CLI token (never exposes token)."""
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        return {
            "authenticated": False,
            "username": None,
            "error": "No Hugging Face access token found. Run `hf auth login` in your terminal.",
        }

    try:
        info = HfApi().whoami()
        return {
            "authenticated": True,
            "username": info.get("name"),
            "account_type": info.get("type"),
            "error": None,
        }
    except Exception as exc:
        return {
            "authenticated": False,
            "username": None,
            "error": f"Authentication check failed ({type(exc).__name__}): {exc}",
        }


def check_in22_conv_access() -> Dict:
    """Check gated dataset metadata and user permission status for ai4bharat/IN22-Conv."""
    from huggingface_hub import HfApi, get_token
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    auth = check_hf_authentication()
    api = HfApi()

    try:
        ds_info = api.dataset_info(IN22_CONV_DATASET_ID)
        gated = getattr(ds_info, "gated", True)
    except GatedRepoError:
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": auth["authenticated"],
            "username": auth.get("username"),
            "gated": True,
            "access_status": "pending_or_denied",
            "can_download": False,
            "http_status": 403,
            "message": (
                f"Access to {IN22_CONV_DATASET_ID} is gated (HTTP 403). "
                f"Request access at {IN22_CONV_URL} and wait for approval."
            ),
        }
    except HfHubHTTPError as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code == 401:
            msg = f"HTTP 401 Unauthorized. Authenticate via `hf auth login` first."
            status = "unauthorized"
        elif code == 403:
            msg = (
                f"HTTP 403 Forbidden / Pending approval for {IN22_CONV_DATASET_ID}. "
                f"Visit {IN22_CONV_URL} to request and confirm dataset access."
            )
            status = "pending_or_denied"
        else:
            msg = f"Hugging Face HTTP {code}: {exc}"
            status = "http_error"
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": auth["authenticated"],
            "username": auth.get("username"),
            "gated": True,
            "access_status": status,
            "can_download": False,
            "http_status": code,
            "message": msg,
        }
    except RepositoryNotFoundError:
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": auth["authenticated"],
            "username": auth.get("username"),
            "gated": True,
            "access_status": "not_found_or_unauthorized",
            "can_download": False,
            "http_status": 404,
            "message": f"Dataset {IN22_CONV_DATASET_ID} was not found or requires authentication.",
        }
    except (requests.RequestException, OSError) as exc:
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": auth["authenticated"],
            "username": auth.get("username"),
            "gated": True,
            "access_status": "network_error",
            "can_download": False,
            "http_status": None,
            "message": f"Network error reaching Hugging Face: {exc}",
        }

    # dataset_info succeeded; verify actual file/config access if authenticated
    if not auth["authenticated"] or not get_token():
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": False,
            "username": None,
            "gated": bool(gated),
            "access_status": "unauthorized",
            "can_download": False,
            "http_status": 401,
            "message": (
                f"{IN22_CONV_DATASET_ID} is a gated dataset. Run `hf auth login` and request access at {IN22_CONV_URL}."
            ),
        }

    try:
        from datasets import get_dataset_config_names

        configs = get_dataset_config_names(IN22_CONV_DATASET_ID)
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": True,
            "username": auth.get("username"),
            "gated": bool(gated),
            "access_status": "approved",
            "can_download": True,
            "http_status": 200,
            "configs": configs,
            "message": f"Access to {IN22_CONV_DATASET_ID} is approved.",
        }
    except Exception as exc:
        err_str = str(exc)
        status_code = 403 if "403" in err_str or "gated" in err_str.lower() else (
            401 if "401" in err_str else None
        )
        return {
            "dataset": IN22_CONV_DATASET_ID,
            "url": IN22_CONV_URL,
            "authenticated": auth["authenticated"],
            "username": auth.get("username"),
            "gated": True,
            "access_status": "pending_or_denied" if status_code == 403 else "error",
            "can_download": False,
            "http_status": status_code,
            "message": err_str,
        }


def download_and_integrate_in22_conv(
    langs: Optional[List[str]] = None,
    preview_samples: int = 2,
) -> Dict:
    """Inspect configs/columns, download SafarSetu language pairs from IN22-Conv,
    and write validated CSVs into datasets/raw/external/en_<lang>_in22conv.csv.
    """
    access = check_in22_conv_access()
    if not access.get("can_download"):
        return {
            "success": False,
            "access": access,
            "fallback_note": "Continuing with existing Samanantar and OPUS-100 datasets.",
        }

    from datasets import get_dataset_split_names, load_dataset

    target_langs = [l for l in (langs or list(SUPPORTED_LANGUAGES.keys())) if l in SUPPORTED_LANGUAGES]
    configs = access.get("configs") or []
    ext_dir = RAW_DATASETS_DIR / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)

    # Determine whether IN22-Conv exposes a multi-way config ('all' / 'default') or per-pair configs
    multi_cfg = next((c for c in ("all", "default") if c in configs), None)
    if multi_cfg is None and configs:
        multi_cfg = configs[0] if len(configs) == 1 else None

    exported: Dict[str, Dict] = {}
    missing_pairs: List[str] = []

    if multi_cfg is not None:
        splits = get_dataset_split_names(IN22_CONV_DATASET_ID, config_name=multi_cfg)
        split_name = "test" if "test" in splits else splits[0]
        ds = load_dataset(IN22_CONV_DATASET_ID, multi_cfg, split=split_name)
        columns = list(ds.column_names)
        eng_col = "eng_Latn" if "eng_Latn" in columns else ("en" if "en" in columns else None)
        if not eng_col:
            raise ValueError(f"English column not found in {IN22_CONV_DATASET_ID} columns: {columns}")

        for code in target_langs:
            tgt_col = SAFARSETU_TO_IN22_COL.get(code)
            if not tgt_col or tgt_col not in columns:
                missing_pairs.append(code)
                continue

            rows_out: List[Dict[str, str]] = []
            seen_eng = set()
            for item in ds:
                eng = normalize_unicode(str(item.get(eng_col, "")))
                tgt = normalize_unicode(str(item.get(tgt_col, "")))
                if not eng or eng.lower() in seen_eng:
                    continue
                valid, _ = validate_pair(eng, tgt, "General communication", code)
                if not valid:
                    continue
                seen_eng.add(eng.lower())
                rows_out.append(
                    {
                        "English": eng,
                        "Target_Language": tgt,
                        "Category": _categorize_english(eng),
                    }
                )

            if not rows_out:
                missing_pairs.append(code)
                continue

            out_csv = ext_dir / f"en_{code}_in22conv.csv"
            tmp_csv = ext_dir / f".en_{code}_in22conv.csv.tmp"
            with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["English", "Target_Language", "Category"])
                writer.writeheader()
                writer.writerows(rows_out)
            tmp_csv.replace(out_csv)

            exported[code] = {
                "config": multi_cfg,
                "split": split_name,
                "source_column": eng_col,
                "target_column": tgt_col,
                "rows_exported": len(rows_out),
                "file": str(out_csv),
                "samples": rows_out[:preview_samples],
            }
    else:
        # Fallback if dataset uses per-pair config names (e.g., eng_Latn-hin_Deva or en-hi)
        for code in target_langs:
            in22_code = SAFARSETU_TO_IN22_COL.get(code, code)
            pair_cfg = next(
                (
                    c
                    for c in configs
                    if (in22_code in c and "eng" in c) or c in (f"en-{code}", f"{code}-en")
                ),
                None,
            )
            if not pair_cfg:
                missing_pairs.append(code)
                continue
            splits = get_dataset_split_names(IN22_CONV_DATASET_ID, config_name=pair_cfg)
            split_name = "test" if "test" in splits else splits[0]
            ds = load_dataset(IN22_CONV_DATASET_ID, pair_cfg, split=split_name)
            columns = list(ds.column_names)
            eng_col = next((c for c in ("eng_Latn", "en", "src", "source") if c in columns), None)
            tgt_col = next((c for c in (in22_code, code, "tgt", "target") if c in columns), None)
            if not eng_col or not tgt_col:
                missing_pairs.append(code)
                continue

            rows_out = []
            seen_eng = set()
            for item in ds:
                eng = normalize_unicode(str(item.get(eng_col, "")))
                tgt = normalize_unicode(str(item.get(tgt_col, "")))
                if not eng or eng.lower() in seen_eng:
                    continue
                valid, _ = validate_pair(eng, tgt, "General communication", code)
                if not valid:
                    continue
                seen_eng.add(eng.lower())
                rows_out.append(
                    {
                        "English": eng,
                        "Target_Language": tgt,
                        "Category": _categorize_english(eng),
                    }
                )

            if not rows_out:
                missing_pairs.append(code)
                continue

            out_csv = ext_dir / f"en_{code}_in22conv.csv"
            tmp_csv = ext_dir / f".en_{code}_in22conv.csv.tmp"
            with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["English", "Target_Language", "Category"])
                writer.writeheader()
                writer.writerows(rows_out)
            tmp_csv.replace(out_csv)

            exported[code] = {
                "config": pair_cfg,
                "split": split_name,
                "source_column": eng_col,
                "target_column": tgt_col,
                "rows_exported": len(rows_out),
                "file": str(out_csv),
                "samples": rows_out[:preview_samples],
            }

    return {
        "success": True,
        "access": access,
        "available_configs": configs,
        "exported_languages": exported,
        "missing_pairs": missing_pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify HF auth and fetch ai4bharat/IN22-Conv.")
    parser.add_argument("--check-only", action="store_true", help="Only check auth & permissions.")
    parser.add_argument("--lang", default="all", help="Comma-separated language codes or 'all'.")
    args = parser.parse_args()

    if args.check_only:
        res = {"auth": check_hf_authentication(), "access": check_in22_conv_access()}
    else:
        lang_list = None if args.lang == "all" else [x.strip() for x in args.lang.split(",") if x.strip()]
        res = download_and_integrate_in22_conv(langs=lang_list)

    print(json.dumps(res, ensure_ascii=False, indent=2))
