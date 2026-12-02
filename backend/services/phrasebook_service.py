"""Curated multilingual phrasebook lookup, emergency phrases, and exact/fuzzy fallback matching."""

from difflib import SequenceMatcher
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from backend.config import Config
from ml.config.model_config import SUPPORTED_LANGUAGES

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")

_CONTRACTIONS = {
    "where's": "where is",
    "what's": "what is",
    "who's": "who is",
    "how's": "how is",
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "don't": "do not",
    "can't": "cannot",
    "won't": "will not",
    "isn't": "is not",
    "it's": "it is",
    "there's": "there is",
    "please": "",
}


def _normalize_for_match(text: str, expand_contractions: bool = False) -> str:
    s = text.lower().strip()
    if expand_contractions:
        for k, v in _CONTRACTIONS.items():
            s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    s = _NON_ALNUM_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


class PhrasebookService:
    """Provides curated travel & emergency phrases and exact/normalized/fuzzy fallback."""

    def __init__(self, phrasebook_path: Optional[Path] = None):
        self.path = phrasebook_path or (Config.DATASETS_DIR / "raw" / "phrasebook_multilingual.json")
        self._entries: List[Dict] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._entries = []
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self._entries = data.get("phrases", [])

    def reload(self) -> None:
        self._load()

    def list_phrases(
        self,
        category: Optional[str] = None,
        language: Optional[str] = None,
        query: Optional[str] = None,
    ) -> List[Dict]:
        """Filter phrasebook entries by category, language availability, and search query."""
        if not self._entries:
            self._load()

        q_norm = _normalize_for_match(query or "")
        results: List[Dict] = []
        for item in self._entries:
            if category and category.lower() != "all":
                if item.get("category", "").lower() != category.lower():
                    continue
            if language and language in SUPPORTED_LANGUAGES:
                if language not in item.get("translations", {}):
                    continue
            if q_norm:
                eng_norm = _normalize_for_match(item.get("english", ""))
                cat_norm = _normalize_for_match(item.get("category", ""))
                trans_blob = " ".join(
                    v.get("text", "") + " " + v.get("transliteration", "")
                    for v in item.get("translations", {}).values()
                ).lower()
                if q_norm not in eng_norm and q_norm not in cat_norm and q_norm not in trans_blob:
                    continue
            results.append(item)
        return results

    def get_emergency_groups(self, language: str = "hi") -> List[Dict]:
        """Return the 6 emergency action cards populated with localized phrases."""
        if not self._entries:
            self._load()

        groups_meta = [
            {
                "id": "medical",
                "title": "Medical Emergency",
                "description": "Urgent hospital, doctor, allergy, and medical help phrases.",
                "urgency": "critical",
                "categories": ["Medical", "Emergency"],
                "keywords": ["doctor", "hospital", "sick", "pain", "medicine", "allergic", "bleeding", "breathe", "medical"],
            },
            {
                "id": "police",
                "title": "Police Assistance",
                "description": "Report theft, passport loss, safety threats, or locate a police station.",
                "urgency": "high",
                "categories": ["Police", "Emergency"],
                "keywords": ["police", "stolen", "robbed", "passport", "unsafe", "complaint", "help"],
            },
            {
                "id": "ambulance",
                "title": "Ambulance",
                "description": "Request emergency medical transport and share accident details.",
                "urgency": "critical",
                "categories": ["Emergency", "Medical"],
                "keywords": ["ambulance", "accident", "unconscious", "injured", "emergency", "108", "112"],
            },
            {
                "id": "lost_person",
                "title": "Lost Person",
                "description": "Ask for directions, report a missing companion, or contact your embassy.",
                "urgency": "high",
                "categories": ["Emergency", "Directions", "Police"],
                "keywords": ["lost", "missing", "child", "friend", "separated", "embassy", "phone", "address"],
            },
            {
                "id": "accommodation",
                "title": "Accommodation Help",
                "description": "Late check-in, locked room, hotel address, and urgent stay issues.",
                "urgency": "medium",
                "categories": ["Hotels"],
                "keywords": ["hotel", "room", "key", "check in", "reservation", "safe", "stay"],
            },
            {
                "id": "transportation",
                "title": "Transportation Help",
                "description": "Reach railway stations, airports, bus stands, or ask for a safe taxi.",
                "urgency": "medium",
                "categories": ["Transportation", "Directions"],
                "keywords": ["station", "airport", "bus", "taxi", "train", "missed", "stop"],
            },
        ]

        output: List[Dict] = []
        for group in groups_meta:
            matched_phrases = []
            for item in self._entries:
                cat = item.get("category", "")
                eng_low = item.get("english", "").lower()
                if cat in group["categories"] or any(kw in eng_low for kw in group["keywords"]):
                    if item.get("emergency") or cat in ("Medical", "Emergency", "Police") or any(
                        kw in eng_low for kw in group["keywords"]
                    ):
                        t_obj = item.get("translations", {}).get(language, {})
                        if t_obj:
                            matched_phrases.append(
                                {
                                    "id": item["id"],
                                    "english": item["english"],
                                    "translated": t_obj.get("text", ""),
                                    "transliteration": t_obj.get("transliteration", ""),
                                    "category": cat,
                                    "emergency": bool(item.get("emergency", False)),
                                }
                            )
            # Prioritize emergency=True items first and deduplicate
            matched_phrases.sort(key=lambda x: (not x["emergency"], x["english"]))
            output.append(
                {
                    "id": group["id"],
                    "title": group["title"],
                    "description": group["description"],
                    "urgency": group["urgency"],
                    "language": language,
                    "phrases": matched_phrases[:8],
                }
            )
        return output

    def find_match(
        self,
        english_text: str,
        target_lang: str,
        min_fuzzy_score: float = 0.72,
    ) -> Optional[Dict]:
        """Search phrasebook using Exact -> Normalized -> Fuzzy matching."""
        if not self._entries:
            self._load()

        raw_clean = english_text.strip().lower()
        norm_basic = _normalize_for_match(english_text, expand_contractions=False)
        norm_expanded = _normalize_for_match(english_text, expand_contractions=True)
        if not norm_basic:
            return None

        # 1. Exact match (case-insensitive)
        for item in self._entries:
            trans = item.get("translations", {}).get(target_lang)
            if not trans:
                continue
            if item["english"].strip().lower() == raw_clean:
                return {
                    "match_type": "exact",
                    "confidence": 1.0,
                    "matched_english": item["english"],
                    "translated_text": trans["text"],
                    "transliteration": trans.get("transliteration", ""),
                    "category": item.get("category", "General"),
                }

        # 2. Normalized match (punctuation / contractions stripped)
        for item in self._entries:
            trans = item.get("translations", {}).get(target_lang)
            if not trans:
                continue
            item_norm = _normalize_for_match(item["english"], expand_contractions=True)
            if item_norm == norm_basic or item_norm == norm_expanded:
                return {
                    "match_type": "normalized",
                    "confidence": 0.96,
                    "matched_english": item["english"],
                    "translated_text": trans["text"],
                    "transliteration": trans.get("transliteration", ""),
                    "category": item.get("category", "General"),
                }

        # 3. Fuzzy match combining SequenceMatcher & token Jaccard overlap
        query_tokens = set(norm_expanded.split())
        best_score = 0.0
        best_item = None
        for item in self._entries:
            trans = item.get("translations", {}).get(target_lang)
            if not trans:
                continue
            cand_norm = _normalize_for_match(item["english"], expand_contractions=True)
            seq_ratio = SequenceMatcher(None, norm_expanded, cand_norm).ratio()
            cand_tokens = set(cand_norm.split())
            jaccard = (
                len(query_tokens & cand_tokens) / max(len(query_tokens | cand_tokens), 1)
            )
            combined = 0.65 * seq_ratio + 0.35 * jaccard
            if combined > best_score:
                best_score = combined
                best_item = (item, trans)

        if best_item and best_score >= min_fuzzy_score:
            item, trans = best_item
            return {
                "match_type": "fuzzy",
                "confidence": round(float(best_score), 3),
                "matched_english": item["english"],
                "translated_text": trans["text"],
                "transliteration": trans.get("transliteration", ""),
                "category": item.get("category", "General"),
            }

        return None


phrasebook_service = PhrasebookService()
