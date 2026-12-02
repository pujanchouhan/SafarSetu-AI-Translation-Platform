"""Unicode normalization, cleaning, and tokenization utilities for English & Indic text."""

import re
import unicodedata
from typing import List

# Retain Indic Unicode blocks (Devanagari, Bengali, Gurmukhi, Tamil, Telugu) + ASCII + basic punctuation
_PUNCT_SPACE_RE = re.compile(r"([?.!,।॥])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ENGLISH_CLEAN_RE = re.compile(r"[^a-z0-9?.!, '\-]")


def normalize_unicode(text: str) -> str:
    """Normalize text to NFC Unicode form and collapse redundant whitespace."""
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFC", text).strip()
    return _MULTI_SPACE_RE.sub(" ", normalized)


def clean_english(text: str) -> str:
    """Clean and normalize an English sentence while preserving sentence-ending punctuation."""
    text = normalize_unicode(text).lower()
    text = _PUNCT_SPACE_RE.sub(r" \1 ", text)
    text = _ENGLISH_CLEAN_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def clean_indic(text: str) -> str:
    """Clean and normalize an Indic-script sentence (Hindi, Punjabi, Bengali, Tamil, Telugu, Marathi)."""
    text = normalize_unicode(text)
    text = _PUNCT_SPACE_RE.sub(r" \1 ", text)
    # Remove stray Latin/control characters only if mixed accidentally, keep Indic letters, digits, marks, punctuation
    cleaned_chars: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "M", "N")) or ch in " ?.!,।॥'-":
            cleaned_chars.append(ch)
    return _MULTI_SPACE_RE.sub(" ", "".join(cleaned_chars)).strip()


def tokenize_sentence(text: str, is_source: bool = True) -> List[str]:
    """Tokenize cleaned text into word tokens."""
    cleaned = clean_english(text) if is_source else clean_indic(text)
    if not cleaned:
        return []
    return cleaned.split(" ")


def detokenize_indic(tokens: List[str]) -> str:
    """Convert generated target tokens back into readable text."""
    filtered = [t for t in tokens if t not in ("<PAD>", "<SOS>", "<EOS>")]
    text = " ".join(filtered)
    text = re.sub(r"\s+([?.!,।॥])", r"\1", text)
    return text.strip()
