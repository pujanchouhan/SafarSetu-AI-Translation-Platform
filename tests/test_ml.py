"""Automated tests for ML preprocessing, tokenization, and Seq2Seq/Attention architectures."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.seq2seq import Seq2SeqNMT, masked_sparse_categorical_crossentropy
from ml.preprocessing.text_cleaner import clean_english, clean_indic, detokenize_indic
from ml.preprocessing.tokenizer import VocabularyTokenizer


def test_text_cleaning_and_tokenization():
    eng = "Where's the   railway station?!"
    cleaned = clean_english(eng)
    assert "railway" in cleaned
    assert "?" in cleaned

    hin = "रेलवे स्टेशन कहाँ है?"
    cleaned_hi = clean_indic(hin)
    assert "रेलवे" in cleaned_hi
    assert detokenize_indic(["रेलवे", "स्टेशन", "कहाँ", "है", "?"]) == "रेलवे स्टेशन कहाँ है?"


def test_vocabulary_tokenizer_oov_and_padding():
    tok = VocabularyTokenizer(is_source=True, max_len=10).fit(["where is the station", "i need a doctor"])
    ids, tokens, oov = tok.encode_tokens("where is the helicopter", add_sos_eos=True)
    assert oov == ["helicopter"]
    assert ids[0] == tok.sos_id
    assert ids[-1] == tok.eos_id
    padded = tok.encode_padded(["where is the station"])
    assert padded.shape == (1, 10)
    assert padded[0, -1] == tok.pad_id


def test_seq2seq_architectures_forward_and_greedy_decode():
    for arch in ("baseline", "bahdanau", "luong"):
        model = Seq2SeqNMT(
            src_vocab_size=20,
            tgt_vocab_size=25,
            embedding_dim=16,
            enc_units=24,
            dec_units=24,
            architecture=arch,
        )
        src = tf.constant([[1, 4, 5, 2, 0, 0]], dtype=tf.int32)
        dec_in = tf.constant([[1, 6, 7, 0, 0]], dtype=tf.int32)
        dec_tgt = tf.constant([[6, 7, 2, 0, 0]], dtype=tf.int32)

        logits = model((src, dec_in), training=False)
        assert logits.shape == (1, 5, 25)

        loss = masked_sparse_categorical_crossentropy(dec_tgt, logits)
        assert float(loss.numpy()) > 0.0

        pred_ids, attn = model.greedy_decode(np.array([[1, 4, 5, 2, 0, 0]]), max_target_len=6)
        assert isinstance(pred_ids, list)
        assert len(pred_ids) >= 1
        assert 0 not in pred_ids
        assert 1 not in pred_ids
        assert attn.shape[1] == 6


def test_empty_and_symbol_only_input_handling():
    from ml.inference.translator import _is_degenerate_prediction

    assert _is_degenerate_prediction([",", ",", "."], ",,.") is True
    assert _is_degenerate_prediction(["मैं", "मैं", "मैं", "मैं", "मैं"], "मैं मैं मैं मैं मैं") is True
    assert _is_degenerate_prediction(["नमस्ते"], "नमस्ते") is False


def test_in22_conv_auth_and_error_handling(monkeypatch):
    from ml.data import fetch_in22_conv

    monkeypatch.setattr(
        fetch_in22_conv,
        "check_in22_conv_access",
        lambda: {
            "dataset": "ai4bharat/IN22-Conv",
            "authenticated": False,
            "gated": True,
            "access_status": "unauthorized",
            "can_download": False,
            "http_status": 401,
            "message": "HTTP 401 Unauthorized",
        },
    )
    res = fetch_in22_conv.download_and_integrate_in22_conv(langs=["hi"])
    assert res["success"] is False
    assert res["access"]["http_status"] == 401
    assert "Samanantar" in res["fallback_note"]
