"""Neural Machine Translation service with honest model availability and phrasebook fallback."""

import json
import logging
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

from backend.config import Config
from backend.services.phrasebook_service import phrasebook_service
from ml.config.model_config import AVAILABLE_ARCHITECTURES, SUPPORTED_LANGUAGES
from ml.inference.translator import NeuralTranslator

logger = logging.getLogger(__name__)

_DEFAULT_SUGGESTIONS = [
    "Where is the railway station?",
    "I need medical help.",
    "Where is the nearest hospital?",
    "I want to book a hotel.",
    "Please help me find the airport.",
]


class NMTService:
    """Manages trained Seq2Seq models, model availability inspection, and fallback translation."""

    def __init__(self):
        self._cache: Dict[Tuple[str, str, str], NeuralTranslator] = {}
        self._lock = threading.Lock()

    def _checkpoint_dir_for(self, target_lang: str, architecture: str, variant: str = "original") -> Path:
        folder = f"{architecture}_finetuned" if variant == "finetuned" else architecture
        return Config.MODEL_CHECKPOINT_DIR / target_lang / folder

    def _has_valid_artifacts(self, ckpt_dir: Path) -> bool:
        required = (
            ckpt_dir / "model.weights.h5",
            ckpt_dir / "config.json",
            ckpt_dir / "source_tokenizer.json",
            ckpt_dir / "target_tokenizer.json",
        )
        return all(p.exists() for p in required)

    def _is_finetuned_passed(self, target_lang: str, architecture: str) -> Tuple[bool, Optional[Dict]]:
        ckpt_dir = self._checkpoint_dir_for(target_lang, architecture, variant="finetuned")
        if not self._has_valid_artifacts(ckpt_dir):
            return False, None
        comp_path = ckpt_dir / "evaluation_comparison.json"
        if not comp_path.exists():
            return False, None
        try:
            data = json.loads(comp_path.read_text(encoding="utf-8"))
            return bool(data.get("passed_evaluation", False)), data
        except Exception:
            return False, None

    def is_model_trained(self, target_lang: str, architecture: str) -> bool:
        if architecture.endswith("_finetuned"):
            base_arch = architecture[: -len("_finetuned")]
            return self._has_valid_artifacts(self._checkpoint_dir_for(target_lang, base_arch, "finetuned"))
        if architecture.endswith("_original"):
            base_arch = architecture[: -len("_original")]
            return self._has_valid_artifacts(self._checkpoint_dir_for(target_lang, base_arch, "original"))
        return self._has_valid_artifacts(self._checkpoint_dir_for(target_lang, architecture, "original"))

    def get_available_architectures(self, target_lang: str) -> List[str]:
        return [
            arch
            for arch in AVAILABLE_ARCHITECTURES
            if self.is_model_trained(target_lang, arch)
        ]

    def resolve_architecture(self, target_lang: str, requested_arch: Optional[str]) -> Optional[str]:
        if requested_arch and (requested_arch.endswith("_finetuned") or requested_arch.endswith("_original")):
            if self.is_model_trained(target_lang, requested_arch):
                return requested_arch
            base_arch = requested_arch.rsplit("_", 1)[0]
            if self.is_model_trained(target_lang, base_arch):
                return base_arch
            return None

        available = self.get_available_architectures(target_lang)
        if not available:
            return None
        if requested_arch and requested_arch != "auto":
            if requested_arch in available:
                return requested_arch
            return None
        for preferred in ("bahdanau", "luong", "baseline"):
            if preferred in available:
                return preferred
        return available[0]

    def _resolve_candidates(self, target_lang: str, resolved_arch: str) -> List[Tuple[str, str]]:
        """Return ordered (base_arch, variant) pairs to attempt, with original always as fallback."""
        if resolved_arch.endswith("_original"):
            return [(resolved_arch[: -len("_original")], "original")]
        if resolved_arch.endswith("_finetuned"):
            base_arch = resolved_arch[: -len("_finetuned")]
            candidates = [(base_arch, "finetuned")]
            if self.is_model_trained(target_lang, base_arch):
                candidates.append((base_arch, "original"))
            return candidates

        base_arch = resolved_arch
        if Config.USE_FINETUNED_MODELS:
            passed, _ = self._is_finetuned_passed(target_lang, base_arch)
            if passed:
                return [(base_arch, "finetuned"), (base_arch, "original")]
        return [(base_arch, "original")]

    def _get_translator(
        self, target_lang: str, architecture: str, variant: str = "original"
    ) -> NeuralTranslator:
        key = (target_lang, architecture, variant)
        with self._lock:
            if key not in self._cache:
                ckpt_dir = self._checkpoint_dir_for(target_lang, architecture, variant=variant)
                self._cache[key] = NeuralTranslator(
                    target_lang=target_lang,
                    architecture=architecture,
                    ckpt_dir=ckpt_dir,
                )
            return self._cache[key]

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def get_languages_status(self) -> List[Dict]:
        """Return supported languages with honest neural model vs phrasebook availability."""
        items = []
        for code, meta in SUPPORTED_LANGUAGES.items():
            trained_archs = self.get_available_architectures(code)
            phrase_count = len(phrasebook_service.list_phrases(language=code))
            items.append(
                {
                    **meta,
                    "neural_model_available": len(trained_archs) > 0,
                    "trained_architectures": trained_archs,
                    "phrasebook_available": phrase_count > 0,
                    "phrasebook_count": phrase_count,
                }
            )
        return items

    def get_models_status(self) -> Dict:
        """Return detailed metadata for every checkpoint on disk."""
        languages = {}
        for code in SUPPORTED_LANGUAGES:
            arch_map = {}
            for arch in AVAILABLE_ARCHITECTURES:
                trained = self.is_model_trained(code, arch)
                passed_ft, ft_comp = self._is_finetuned_passed(code, arch)
                has_ft = self.is_model_trained(code, f"{arch}_finetuned")
                entry: Dict = {
                    "trained": trained,
                    "loaded_in_memory": (code, arch, "original") in self._cache
                    or (code, arch, "finetuned") in self._cache,
                    "finetuned_available": has_ft,
                    "finetuned_active": bool(Config.USE_FINETUNED_MODELS and passed_ft),
                }
                if ft_comp:
                    entry["finetuned_comparison"] = {
                        "passed_evaluation": ft_comp.get("passed_evaluation"),
                        "gate_checks": ft_comp.get("gate_checks"),
                        "validation": ft_comp.get("validation"),
                        "travel_test": ft_comp.get("travel_test"),
                    }
                if trained:
                    meta_path = Config.MODEL_CHECKPOINT_DIR / code / arch / "training_metadata.json"
                    eval_path = Config.MODEL_CHECKPOINT_DIR / code / arch / "evaluation.json"
                    if meta_path.exists():
                        entry["metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))
                    if eval_path.exists():
                        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
                        entry["evaluation"] = {
                            "corpus_bleu": eval_data.get("corpus_bleu"),
                            "bleu_1": eval_data.get("bleu_1"),
                            "bleu_2": eval_data.get("bleu_2"),
                            "test_samples": eval_data.get("test_samples"),
                        }
                arch_map[arch] = entry
            languages[code] = arch_map
        return {
            "languages": languages,
            "default_language": Config.DEFAULT_TARGET_LANGUAGE,
            "default_architecture": Config.DEFAULT_NMT_MODEL,
            "use_finetuned_models": Config.USE_FINETUNED_MODELS,
        }

    def translate(
        self,
        text: str,
        target_lang: str,
        architecture: Optional[str] = None,
        prefer_phrasebook_on_oov: bool = True,
    ) -> Dict:
        """Translate English text using trained Seq2Seq NMT with transparent phrasebook fallback."""
        if not text or not any(ch.isalpha() for ch in text):
            return {
                "success": False,
                "source_text": text,
                "source_language": "en",
                "target_language": target_lang,
                "translated_text": "",
                "engine": "validation",
                "translation_source": "Input Validation",
                "is_predefined_phrasebook": False,
                "neural_model_available": bool(self.get_available_architectures(target_lang)),
                "model_name": "none",
                "error": "Please enter valid English words or travel sentences (symbols or numbers alone cannot be translated).",
                "suggestions": _DEFAULT_SUGGESTIONS,
                "source_tokens": [],
                "target_tokens": [],
                "attention_matrix": [],
                "oov_tokens": [],
                "oov_ratio": 1.0,
            }

        resolved_arch = self.resolve_architecture(target_lang, architecture)

        # Case 1: Requested architecture/language has no trained neural model
        if resolved_arch is None:
            fallback = phrasebook_service.find_match(text, target_lang, min_fuzzy_score=0.72)
            if fallback:
                return {
                    "success": True,
                    "source_text": text,
                    "source_language": "en",
                    "target_language": target_lang,
                    "translated_text": fallback["translated_text"],
                    "transliteration": fallback["transliteration"],
                    "engine": "phrasebook_fallback",
                    "translation_source": "Predefined Travel Phrasebook (Neural Model Unavailable)",
                    "is_predefined_phrasebook": True,
                    "neural_model_available": False,
                    "model_name": "phrasebook_fallback",
                    "fallback_reason": (
                        f"No trained neural model is available for {SUPPORTED_LANGUAGES[target_lang]['name']}."
                    ),
                    "phrasebook_match": fallback,
                    "source_tokens": [],
                    "target_tokens": [],
                    "attention_matrix": [],
                    "oov_tokens": [],
                    "oov_ratio": 0.0,
                }
            return {
                "success": False,
                "source_text": text,
                "source_language": "en",
                "target_language": target_lang,
                "translated_text": "",
                "engine": "unavailable",
                "translation_source": "Unavailable",
                "is_predefined_phrasebook": False,
                "neural_model_available": False,
                "model_name": "none",
                "error": (
                    f"No trained neural translation model is available for {SUPPORTED_LANGUAGES[target_lang]['name']} "
                    "and no matching entry was found in the curated travel phrasebook."
                ),
                "suggestions": _DEFAULT_SUGGESTIONS,
                "source_tokens": [],
                "target_tokens": [],
                "attention_matrix": [],
                "oov_tokens": [],
                "oov_ratio": 0.0,
            }

        # Case 2: Trained neural model is available -> run genuine inference (prefer passing fine-tuned, fallback to original)
        candidates = self._resolve_candidates(target_lang, resolved_arch)
        nmt_result = None
        active_arch = candidates[0][0]
        active_variant = candidates[0][1]
        last_err: Optional[Exception] = None

        for cand_arch, cand_variant in candidates:
            try:
                translator = self._get_translator(target_lang, cand_arch, variant=cand_variant)
                nmt_result = translator.translate(text)
                active_arch = cand_arch
                active_variant = cand_variant
                break
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Checkpoint load/inference failed for %s/%s (%s): %s. Trying fallback...",
                    target_lang,
                    cand_arch,
                    cand_variant,
                    exc,
                )

        if nmt_result is None:
            raise RuntimeError(f"All neural model candidates failed for {target_lang}/{resolved_arch}: {last_err}")

        source_label = (
            f"Seq2Seq NMT ({active_arch.title()} Fine-Tuned)"
            if active_variant == "finetuned"
            else f"Seq2Seq NMT ({active_arch.title()})"
        )

        unusable_output = (
            bool(nmt_result.get("empty_input_tokens"))
            or bool(nmt_result.get("degenerate_output"))
            or not nmt_result["translated_text"].strip()
            or nmt_result["unk_output_count"] > 0
            or nmt_result["oov_ratio"] >= 0.35
        )

        # Check phrasebook fallback when input has high OOV or neural output is degenerate/empty
        if prefer_phrasebook_on_oov and unusable_output:
            fallback = phrasebook_service.find_match(text, target_lang, min_fuzzy_score=0.72)
            if fallback:
                return {
                    "success": True,
                    "source_text": text,
                    "source_language": "en",
                    "target_language": target_lang,
                    "translated_text": fallback["translated_text"],
                    "transliteration": fallback["transliteration"],
                    "engine": "phrasebook_fallback",
                    "translation_source": f"Predefined Travel Phrasebook ({fallback['match_type']} match fallback)",
                    "is_predefined_phrasebook": True,
                    "neural_model_available": True,
                    "model_name": f"phrasebook_fallback_from_{active_arch}",
                    "checkpoint_variant": active_variant,
                    "fallback_reason": (
                        "Out-of-vocabulary terms or low neural confidence triggered curated phrasebook fallback."
                    ),
                    "phrasebook_match": fallback,
                    "neural_attempt": {
                        "architecture": active_arch,
                        "checkpoint_variant": active_variant,
                        "raw_output": nmt_result["translated_text"],
                        "oov_tokens": nmt_result["oov_tokens"],
                        "oov_ratio": nmt_result["oov_ratio"],
                    },
                    "source_tokens": nmt_result["source_tokens"],
                    "target_tokens": nmt_result["target_tokens"],
                    "attention_matrix": nmt_result["attention_matrix"],
                    "oov_tokens": nmt_result["oov_tokens"],
                    "oov_ratio": nmt_result["oov_ratio"],
                }

        # Handle still-empty neural sequence gracefully with domain suggestions
        if not nmt_result["translated_text"].strip():
            return {
                "success": False,
                "source_text": text,
                "source_language": "en",
                "target_language": target_lang,
                "translated_text": "",
                "engine": "neural_nmt",
                "translation_source": source_label,
                "is_predefined_phrasebook": False,
                "neural_model_available": True,
                "model_name": f"seq2seq_{active_arch}",
                "checkpoint_variant": active_variant,
                "out_of_domain": True,
                "error": (
                    "Input is outside the trained travel vocabulary and did not match a curated phrasebook entry. "
                    "Try a shorter travel, direction, hotel, or emergency sentence."
                ),
                "suggestions": _DEFAULT_SUGGESTIONS,
                "source_tokens": nmt_result["source_tokens"],
                "target_tokens": nmt_result["target_tokens"],
                "attention_matrix": nmt_result["attention_matrix"],
                "oov_tokens": nmt_result["oov_tokens"],
                "oov_ratio": nmt_result["oov_ratio"],
            }

        low_confidence = bool(nmt_result.get("degenerate_output")) or nmt_result["oov_ratio"] >= 0.45
        warning_parts = []
        if nmt_result["oov_tokens"]:
            warning_parts.append(
                f"Out-of-vocabulary word(s): {', '.join(nmt_result['oov_tokens'])}"
            )
        if low_confidence:
            warning_parts.append(
                "Input appears out-of-domain for the travel NMT corpus; neural confidence is low."
            )

        return {
            "success": True,
            "source_text": text,
            "source_language": "en",
            "target_language": target_lang,
            "translated_text": nmt_result["translated_text"],
            "transliteration": "",
            "engine": "neural_nmt",
            "translation_source": source_label,
            "is_predefined_phrasebook": False,
            "neural_model_available": True,
            "model_name": f"seq2seq_{active_arch}",
            "architecture": active_arch,
            "checkpoint_variant": active_variant,
            "low_confidence": low_confidence,
            "out_of_domain": low_confidence,
            "oov_warning": " • ".join(warning_parts) if warning_parts else None,
            "suggestions": _DEFAULT_SUGGESTIONS if low_confidence else [],
            "source_tokens": nmt_result["source_tokens"],
            "target_tokens": nmt_result["target_tokens"],
            "attention_matrix": nmt_result["attention_matrix"],
            "oov_tokens": nmt_result["oov_tokens"],
            "oov_ratio": nmt_result["oov_ratio"],
        }


nmt_service = NMTService()
