"""Automated tests for phrasebook lookup, emergency groups, and fuzzy fallback."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.services.phrasebook_service import phrasebook_service


def test_phrasebook_exact_normalized_and_fuzzy_matching():
    exact = phrasebook_service.find_match("Where is the railway station?", "hi")
    assert exact is not None
    assert exact["match_type"] == "exact"
    assert "रेलवे" in exact["translated_text"]

    norm = phrasebook_service.find_match("where's the railway station", "pa")
    assert norm is not None
    assert norm["match_type"] in ("normalized", "fuzzy")
    assert "ਰੇਲਵੇ" in norm["translated_text"]

    fuzzy = phrasebook_service.find_match("Where is nearest hospital please", "bn")
    assert fuzzy is not None
    assert "হাসপাতাল" in fuzzy["translated_text"]

    unrelated = phrasebook_service.find_match("Quantum entanglement drives superluminal teleportation", "hi")
    assert unrelated is None


def test_emergency_groups_cover_six_categories():
    groups = phrasebook_service.get_emergency_groups("ta")
    ids = [g["id"] for g in groups]
    assert ids == ["medical", "police", "ambulance", "lost_person", "accommodation", "transportation"]
    assert all(len(g["phrases"]) > 0 for g in groups)
