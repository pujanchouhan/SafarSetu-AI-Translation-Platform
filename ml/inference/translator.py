"""Runtime inference engine loading trained Seq2Seq models and extracting attention weights."""

import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from ml.config.model_config import CHECKPOINTS_DIR, SPECIAL_TOKENS
from ml.models.seq2seq import Seq2SeqNMT
from ml.preprocessing.text_cleaner import detokenize_indic
from ml.preprocessing.tokenizer import VocabularyTokenizer

_PUNCT_STRINGS = {".", ",", "?", "!", "।", "॥", "-", "'"}


def _has_letter_chars(text: str) -> bool:
    return any(unicodedata.category(ch).startswith("L") for ch in text)


def _is_degenerate_prediction(
    tokens: List[str],
    translated_text: str,
    source_word_count: int = 1,
) -> bool:
    """Detect empty, punctuation-only, single-word collapsed stubs, or looping decoder outputs."""
    if not translated_text.strip() or not _has_letter_chars(translated_text):
        return True
    word_tokens = [t for t in tokens if t not in _PUNCT_STRINGS and t not in SPECIAL_TOKENS]
    if not word_tokens:
        return True
    # Multi-word English sentence collapsing into a 1-word target stub indicates undertrained decoder
    if source_word_count >= 3 and len(word_tokens) <= 1:
        return True
    if len(word_tokens) >= 5 and len(set(word_tokens)) <= 2:
        return True
    return False


class NeuralTranslator:
    """Loads a trained Seq2Seq checkpoint and runs greedy decoding with attention capture."""

    def __init__(
        self,
        target_lang: str = "hi",
        architecture: str = "bahdanau",
        ckpt_dir: Path | None = None,
    ):
        self.target_lang = target_lang
        self.architecture = architecture
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (CHECKPOINTS_DIR / target_lang / architecture)

        weights_path = self.ckpt_dir / "model.weights.h5"
        config_path = self.ckpt_dir / "config.json"
        src_tok_path = self.ckpt_dir / "source_tokenizer.json"
        tgt_tok_path = self.ckpt_dir / "target_tokenizer.json"

        for required in (weights_path, config_path, src_tok_path, tgt_tok_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Trained model artifact missing: {required}"
                )

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.src_tok = VocabularyTokenizer.load(src_tok_path)
        self.tgt_tok = VocabularyTokenizer.load(tgt_tok_path)
        self.tgt_punct_ids: Set[int] = {
            idx
            for tok, idx in self.tgt_tok.word_to_idx.items()
            if tok in _PUNCT_STRINGS
        }

        self.model = Seq2SeqNMT(
            src_vocab_size=self.config["src_vocab_size"],
            tgt_vocab_size=self.config["tgt_vocab_size"],
            embedding_dim=self.config["embedding_dim"],
            enc_units=self.config["encoder_units"],
            dec_units=self.config["decoder_units"],
            architecture=self.architecture,
            dropout_rate=self.config.get("dropout_rate", 0.2),
        )
        self.model.build_model_graph(
            src_len=int(self.config["src_seq_len"]),
            tgt_len=int(self.config["tgt_seq_len"]),
        )
        self.model.load_weights(str(weights_path))

    def translate(self, text: str) -> Dict:
        """Translate an English string and return tokens, OOV stats, and attention matrix."""
        _, clean_tokens, oov_tokens = self.src_tok.encode_tokens(text, add_sos_eos=True)
        content_tokens = [t for t in clean_tokens if t not in _PUNCT_STRINGS]

        if not clean_tokens or not content_tokens:
            return {
                "translated_text": "",
                "source_tokens": [],
                "target_tokens": [],
                "oov_tokens": oov_tokens,
                "oov_ratio": 1.0,
                "unk_output_count": 0,
                "attention_matrix": [],
                "architecture": self.architecture,
                "target_lang": self.target_lang,
                "empty_input_tokens": True,
                "degenerate_output": True,
            }

        enc_input = self.src_tok.encode_padded([text], add_sos_eos=True)

        # Actual non-pad source token labels for attention visualization (<SOS> + tokens + <EOS>)
        src_labels = ["<SOS>"] + clean_tokens[: max(0, enc_input.shape[1] - 2)] + ["<EOS>"]
        src_len_actual = min(len(src_labels), enc_input.shape[1])

        predicted_ids, attn_matrix = self.model.greedy_decode(
            enc_input,
            max_target_len=int(self.config["max_target_len"]),
            punctuation_ids=self.tgt_punct_ids,
            min_decode_steps=1,
        )
        target_tokens = self.tgt_tok.decode_ids(predicted_ids, stop_at_eos=True)
        translated_text = detokenize_indic(target_tokens)

        oov_ratio = len(oov_tokens) / max(len(clean_tokens), 1)
        unk_output_count = sum(1 for tok in target_tokens if tok == "<UNK>")
        degenerate_output = _is_degenerate_prediction(
            target_tokens,
            translated_text,
            source_word_count=len(content_tokens),
        )

        # Slice attention matrix to match actual source & target tokens
        trimmed_attn: List[List[float]] = []
        if self.architecture in ("bahdanau", "luong") and attn_matrix.size > 0:
            rows = min(len(target_tokens), attn_matrix.shape[0])
            for r in range(rows):
                row_vals = [round(float(v), 4) for v in attn_matrix[r, :src_len_actual]]
                trimmed_attn.append(row_vals)

        return {
            "translated_text": translated_text,
            "source_tokens": src_labels[:src_len_actual],
            "target_tokens": target_tokens,
            "oov_tokens": oov_tokens,
            "oov_ratio": round(float(oov_ratio), 3),
            "unk_output_count": unk_output_count,
            "attention_matrix": trimmed_attn,
            "architecture": self.architecture,
            "target_lang": self.target_lang,
            "empty_input_tokens": False,
            "degenerate_output": degenerate_output,
        }
