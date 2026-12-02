"""Vocabulary builder and sequence padding tokenizer with JSON serialization."""

from collections import Counter
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from ml.config.model_config import SPECIAL_TOKENS
from ml.preprocessing.text_cleaner import tokenize_sentence


class VocabularyTokenizer:
    """Word-level vocabulary with special tokens, padding, and OOV tracking."""

    def __init__(self, is_source: bool = True, min_freq: int = 1, max_len: Optional[int] = None):
        self.is_source = is_source
        self.min_freq = min_freq
        self.max_len = max_len
        self.word_to_idx: Dict[str, int] = dict(SPECIAL_TOKENS)
        self.idx_to_word: Dict[int, str] = {idx: tok for tok, idx in SPECIAL_TOKENS.items()}
        self.word_counts: Dict[str, int] = {}

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS["<PAD>"]

    @property
    def sos_id(self) -> int:
        return SPECIAL_TOKENS["<SOS>"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS["<EOS>"]

    @property
    def unk_id(self) -> int:
        return SPECIAL_TOKENS["<UNK>"]

    @property
    def vocab_size(self) -> int:
        return len(self.word_to_idx)

    def fit(self, sentences: Iterable[str]) -> "VocabularyTokenizer":
        """Build vocabulary from corpus sentences."""
        counter: Counter = Counter()
        observed_max = 0
        for sentence in sentences:
            tokens = tokenize_sentence(sentence, is_source=self.is_source)
            counter.update(tokens)
            observed_max = max(observed_max, len(tokens) + 2)  # room for SOS/EOS

        self.word_counts = dict(counter)
        for word, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq >= self.min_freq and word not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word

        if self.max_len is None:
            self.max_len = max(observed_max, 8)
        return self

    def encode_tokens(self, sentence: str, add_sos_eos: bool = True) -> Tuple[List[int], List[str], List[str]]:
        """Encode sentence into token IDs and also return tokens and any OOV words."""
        tokens = tokenize_sentence(sentence, is_source=self.is_source)
        oov_tokens = [tok for tok in tokens if tok not in self.word_to_idx]
        ids = [self.word_to_idx.get(tok, self.unk_id) for tok in tokens]
        if add_sos_eos:
            ids = [self.sos_id] + ids + [self.eos_id]
        return ids, tokens, oov_tokens

    def encode_padded(self, sentences: Iterable[str], add_sos_eos: bool = True) -> np.ndarray:
        """Convert sentences into a zero-padded 2D integer numpy array."""
        max_len = self.max_len or 28
        sequences = []
        for sentence in sentences:
            ids, _, _ = self.encode_tokens(sentence, add_sos_eos=add_sos_eos)
            if len(ids) > max_len:
                ids = ids[: max_len - 1] + ([self.eos_id] if add_sos_eos else [ids[max_len - 1]])
            else:
                ids = ids + [self.pad_id] * (max_len - len(ids))
            sequences.append(ids)
        return np.array(sequences, dtype=np.int32)

    def decode_ids(self, ids: Iterable[int], stop_at_eos: bool = True) -> List[str]:
        """Convert token IDs back into string tokens."""
        tokens: List[str] = []
        for idx in ids:
            idx_int = int(idx)
            if idx_int == self.pad_id:
                continue
            if idx_int == self.sos_id:
                continue
            if stop_at_eos and idx_int == self.eos_id:
                break
            tokens.append(self.idx_to_word.get(idx_int, "<UNK>"))
        return tokens

    def save(self, path: Path) -> None:
        """Persist tokenizer vocabulary and settings to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "is_source": self.is_source,
            "min_freq": self.min_freq,
            "max_len": self.max_len,
            "word_to_idx": self.word_to_idx,
            "word_counts": self.word_counts,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VocabularyTokenizer":
        """Load tokenizer vocabulary and settings from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(
            is_source=payload["is_source"],
            min_freq=payload["min_freq"],
            max_len=payload["max_len"],
        )
        tok.word_to_idx = {str(k): int(v) for k, v in payload["word_to_idx"].items()}
        tok.idx_to_word = {int(v): str(k) for k, v in tok.word_to_idx.items()}
        tok.word_counts = {str(k): int(v) for k, v in payload.get("word_counts", {}).items()}
        return tok
