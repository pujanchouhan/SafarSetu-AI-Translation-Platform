"""Option A Fine-Tuning Pipeline, LR Scheduling, Loss Plotting, and Original-vs-Finetuned Evaluation.

Features:
- Loads existing trained Seq2Seq weights + preserves tokenizer/vocabulary indices [0..base-1].
- Supports both `processed` and curated domain `finetune` dataset splits via `--dataset` or `dataset_dir`.
- Uses teacher forcing, configurable batch size & low learning rate, ReduceLROnPlateau,
  EarlyStopping, ModelCheckpoint, and per-epoch LR history tracking.
- Saves fine-tuned checkpoint separately (e.g. `ml/checkpoints/hi/bahdanau_finetuned`) and NEVER
  overwrites original checkpoints unless `--allow-overwrite-base` is explicitly passed.
- Generates real Matplotlib training/validation loss & BLEU comparison charts and writes a complete
  `evaluation_comparison.json` gate report comparing Original vs Fine-tuned models with SacreBLEU.
"""

import argparse
from collections import Counter
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sacrebleu
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import (
    AVAILABLE_ARCHITECTURES,
    CHECKPOINTS_DIR,
    DATASETS_DIR,
    NMTConfig,
    PROCESSED_DATASETS_DIR,
)
from ml.inference.translator import NeuralTranslator
from ml.models.seq2seq import (
    Seq2SeqNMT,
    masked_sparse_categorical_crossentropy,
    masked_token_accuracy,
)
from ml.preprocessing.text_cleaner import tokenize_sentence
from ml.preprocessing.tokenizer import VocabularyTokenizer
from ml.training.train import prepare_teacher_forcing_tensors

FINETUNE_DATASETS_DIR = DATASETS_DIR / "finetune"


class _LearningRateTracker(tf.keras.callbacks.Callback):
    """Record optimizer learning rate after every epoch into logs."""

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and self.model and hasattr(self.model, "optimizer"):
            lr_val = self.model.optimizer.learning_rate
            try:
                logs["learning_rate"] = float(tf.keras.backend.get_value(lr_val))
            except Exception:
                logs["learning_rate"] = float(lr_val)


def extend_vocabulary(
    base_tok: VocabularyTokenizer,
    sentences: List[str],
    min_freq: int = 1,
    max_len: Optional[int] = None,
) -> Tuple[VocabularyTokenizer, int]:
    """Return a copy of `base_tok` with new tokens appended at the end of the vocabulary."""
    extended = copy.deepcopy(base_tok)
    if max_len is not None:
        extended.max_len = max(int(extended.max_len or 0), int(max_len))

    counter: Counter = Counter()
    for sentence in sentences:
        counter.update(tokenize_sentence(sentence, is_source=extended.is_source))

    added = 0
    for word, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if freq >= min_freq and word not in extended.word_to_idx:
            idx = len(extended.word_to_idx)
            extended.word_to_idx[word] = idx
            extended.idx_to_word[idx] = word
            added += 1

    for word, freq in counter.items():
        extended.word_counts[word] = extended.word_counts.get(word, 0) + int(freq)

    return extended, added


def compute_corpus_oov_rate(sentences: List[str], tokenizer: VocabularyTokenizer) -> Dict[str, float]:
    """Measure token coverage and OOV rate of `sentences` against `tokenizer`."""
    total_tokens = 0
    oov_tokens = 0
    for sentence in sentences:
        _, tokens, oov = tokenizer.encode_tokens(sentence, add_sos_eos=False)
        total_tokens += len(tokens)
        oov_tokens += len(oov)

    rate = round((oov_tokens / total_tokens) * 100.0, 2) if total_tokens else 0.0
    return {
        "total_tokens": total_tokens,
        "oov_tokens": oov_tokens,
        "oov_rate_percent": rate,
    }


def _copy_embedding_prefix(old_emb: tf.keras.layers.Layer, new_emb: tf.keras.layers.Layer) -> int:
    old_w = old_emb.get_weights()[0]
    new_w = new_emb.get_weights()[0].copy()
    rows = min(old_w.shape[0], new_w.shape[0])
    new_w[:rows] = old_w[:rows]
    new_emb.set_weights([new_w])
    return rows


def _copy_output_dense_prefix(old_dense: tf.keras.layers.Dense, new_dense: tf.keras.layers.Dense) -> int:
    old_kernel, old_bias = old_dense.get_weights()
    new_kernel, new_bias = new_dense.get_weights()
    new_kernel = new_kernel.copy()
    new_bias = new_bias.copy()
    cols = min(old_kernel.shape[1], new_kernel.shape[1])
    new_kernel[:, :cols] = old_kernel[:, :cols]
    new_bias[:cols] = old_bias[:cols]
    new_dense.set_weights([new_kernel, new_bias])
    return cols


def transfer_weights_with_vocab_growth(
    base_model: Seq2SeqNMT,
    target_model: Seq2SeqNMT,
) -> Dict[str, int]:
    """Copy compatible encoder/decoder/attention weights and resize vocab matrices safely."""
    src_rows = _copy_embedding_prefix(base_model.encoder.embedding, target_model.encoder.embedding)
    target_model.encoder.lstm.set_weights(base_model.encoder.lstm.get_weights())

    tgt_rows = _copy_embedding_prefix(base_model.decoder.embedding, target_model.decoder.embedding)
    target_model.decoder.lstm.set_weights(base_model.decoder.lstm.get_weights())

    if base_model.decoder.attention is not None and target_model.decoder.attention is not None:
        target_model.decoder.attention.set_weights(base_model.decoder.attention.get_weights())

    if hasattr(base_model.decoder, "luong_combine") and hasattr(target_model.decoder, "luong_combine"):
        target_model.decoder.luong_combine.set_weights(base_model.decoder.luong_combine.get_weights())

    fc_cols = _copy_output_dense_prefix(base_model.decoder.fc, target_model.decoder.fc)
    return {
        "transferred_src_embeddings": int(src_rows),
        "transferred_tgt_embeddings": int(tgt_rows),
        "transferred_vocab_logits": int(fc_cols),
    }


def _resolve_dataset_dir(target_lang: str, dataset_choice: str = "processed", dataset_dir: Optional[Path] = None) -> Path:
    if dataset_dir is not None:
        return Path(dataset_dir)
    if dataset_choice == "finetune":
        return FINETUNE_DATASETS_DIR / target_lang
    return PROCESSED_DATASETS_DIR / target_lang


def prepare_finetune_plan(
    target_lang: str,
    architecture: str = "bahdanau",
    extend_vocab: bool = True,
    min_freq: int = 1,
    learning_rate: float = 3e-4,
    epochs: int = 20,
    batch_size: int = 32,
    patience: int = 6,
    output_dir: Optional[Path] = None,
    allow_overwrite_base: bool = False,
    dataset_dir: Optional[Path] = None,
    dataset_choice: str = "processed",
) -> Dict:
    """Validate datasets, base checkpoint compatibility, vocab plan, and safe output directory."""
    if architecture not in AVAILABLE_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose from {AVAILABLE_ARCHITECTURES}")

    lang_dir = _resolve_dataset_dir(target_lang, dataset_choice=dataset_choice, dataset_dir=dataset_dir)
    train_path = lang_dir / "train.csv"
    val_path = lang_dir / "validation.csv"
    test_path = lang_dir / "test.csv"
    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Required split missing: {p}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    base_ckpt_dir = CHECKPOINTS_DIR / target_lang / architecture
    resolved_out_dir = (
        Path(output_dir)
        if output_dir is not None
        else (CHECKPOINTS_DIR / target_lang / f"{architecture}_finetuned")
    )
    if resolved_out_dir.resolve() == base_ckpt_dir.resolve() and not allow_overwrite_base:
        raise ValueError(
            f"Refusing to overwrite baseline checkpoint directory {base_ckpt_dir}. "
            "Use a distinct output directory or pass --allow-overwrite-base explicitly."
        )

    base_weights = base_ckpt_dir / "model.weights.h5"
    base_cfg_path = base_ckpt_dir / "config.json"
    base_src_tok_path = base_ckpt_dir / "source_tokenizer.json"
    base_tgt_tok_path = base_ckpt_dir / "target_tokenizer.json"
    has_base_checkpoint = all(p.exists() for p in (base_weights, base_cfg_path, base_src_tok_path, base_tgt_tok_path))

    src_texts = train_df["English"].astype(str).tolist()
    tgt_texts = train_df["Target_Language"].astype(str).tolist()
    val_src_texts = val_df["English"].astype(str).tolist()
    val_tgt_texts = val_df["Target_Language"].astype(str).tolist()

    if has_base_checkpoint:
        base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
        base_src_tok = VocabularyTokenizer.load(base_src_tok_path)
        base_tgt_tok = VocabularyTokenizer.load(base_tgt_tok_path)
        base_src_vocab = base_src_tok.vocab_size
        base_tgt_vocab = base_tgt_tok.vocab_size
        val_oov_before = compute_corpus_oov_rate(val_src_texts, base_src_tok)

        if extend_vocab:
            src_tok, added_src = extend_vocabulary(
                base_src_tok, src_texts, min_freq=min_freq, max_len=base_cfg.get("max_source_len", 24)
            )
            tgt_tok, added_tgt = extend_vocabulary(
                base_tgt_tok, tgt_texts, min_freq=min_freq, max_len=base_cfg.get("max_target_len", 28)
            )
        else:
            src_tok = copy.deepcopy(base_src_tok)
            tgt_tok = copy.deepcopy(base_tgt_tok)
            added_src = 0
            added_tgt = 0

        embedding_dim = int(base_cfg.get("embedding_dim", 128))
        encoder_units = int(base_cfg.get("encoder_units", 192))
        decoder_units = int(base_cfg.get("decoder_units", 192))
        dropout_rate = float(base_cfg.get("dropout_rate", 0.2))
        max_source_len = int(src_tok.max_len or base_cfg.get("max_source_len", 24))
        max_target_len = int(tgt_tok.max_len or base_cfg.get("max_target_len", 28))
        init_mode = "warm_start_extend_vocab" if extend_vocab else "warm_start_preserve_vocab"
    else:
        default_cfg = NMTConfig(target_lang=target_lang, architecture=architecture)
        base_cfg = default_cfg.to_dict()
        base_src_vocab = 0
        base_tgt_vocab = 0
        val_oov_before = {"total_tokens": 0, "oov_tokens": 0, "oov_rate_percent": 100.0}
        src_tok = VocabularyTokenizer(
            is_source=True, min_freq=min_freq, max_len=default_cfg.max_source_len
        ).fit(src_texts)
        tgt_tok = VocabularyTokenizer(
            is_source=False, min_freq=min_freq, max_len=default_cfg.max_target_len
        ).fit(tgt_texts)
        added_src = src_tok.vocab_size
        added_tgt = tgt_tok.vocab_size
        embedding_dim = default_cfg.embedding_dim
        encoder_units = default_cfg.encoder_units
        decoder_units = default_cfg.decoder_units
        dropout_rate = default_cfg.dropout_rate
        max_source_len = int(src_tok.max_len or default_cfg.max_source_len)
        max_target_len = int(tgt_tok.max_len or default_cfg.max_target_len)
        init_mode = "cold_start_new_language"

    val_oov_after = compute_corpus_oov_rate(val_src_texts, src_tok)
    tgt_oov_after = compute_corpus_oov_rate(val_tgt_texts, tgt_tok)

    plan = {
        "target_lang": target_lang,
        "architecture": architecture,
        "dataset_dir": str(lang_dir),
        "init_mode": init_mode,
        "has_base_checkpoint": has_base_checkpoint,
        "base_checkpoint_dir": str(base_ckpt_dir) if has_base_checkpoint else None,
        "output_checkpoint_dir": str(resolved_out_dir),
        "dataset_rows": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "vocab": {
            "base_src_vocab_size": base_src_vocab,
            "base_tgt_vocab_size": base_tgt_vocab,
            "new_src_vocab_size": src_tok.vocab_size,
            "new_tgt_vocab_size": tgt_tok.vocab_size,
            "added_src_tokens": added_src,
            "added_tgt_tokens": added_tgt,
            "val_src_oov_before": val_oov_before,
            "val_src_oov_after": val_oov_after,
            "val_tgt_oov_after": tgt_oov_after,
        },
        "hyperparameters": {
            "embedding_dim": embedding_dim,
            "encoder_units": encoder_units,
            "decoder_units": decoder_units,
            "dropout_rate": dropout_rate,
            "max_source_len": max_source_len,
            "max_target_len": max_target_len,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "early_stopping_patience": patience,
            "clipnorm": 1.0,
        },
    }

    return {
        "plan": plan,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "src_tok": src_tok,
        "tgt_tok": tgt_tok,
        "base_ckpt_dir": base_ckpt_dir if has_base_checkpoint else None,
        "base_cfg": base_cfg,
        "output_dir": resolved_out_dir,
        "dataset_dir": lang_dir,
    }


def build_initialized_finetune_model(prepared: Dict) -> Tuple[Seq2SeqNMT, Dict[str, int]]:
    """Construct the target Seq2Seq model and transfer base weights cleanly."""
    plan = prepared["plan"]
    hp = plan["hyperparameters"]
    src_tok: VocabularyTokenizer = prepared["src_tok"]
    tgt_tok: VocabularyTokenizer = prepared["tgt_tok"]

    tgt_dec_len = max(int(tgt_tok.max_len or hp["max_target_len"]) - 1, 2)
    src_enc_len = int(src_tok.max_len or hp["max_source_len"])

    target_model = Seq2SeqNMT(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        embedding_dim=hp["embedding_dim"],
        enc_units=hp["encoder_units"],
        dec_units=hp["decoder_units"],
        architecture=plan["architecture"],
        dropout_rate=hp["dropout_rate"],
    )
    target_model.build_model_graph(src_len=src_enc_len, tgt_len=tgt_dec_len)

    transfer_stats: Dict[str, int] = {}
    if prepared["base_ckpt_dir"] is not None:
        base_cfg = prepared["base_cfg"]
        base_dir: Path = prepared["base_ckpt_dir"]
        base_src_tok = VocabularyTokenizer.load(base_dir / "source_tokenizer.json")
        base_tgt_tok = VocabularyTokenizer.load(base_dir / "target_tokenizer.json")

        base_model = Seq2SeqNMT(
            src_vocab_size=base_src_tok.vocab_size,
            tgt_vocab_size=base_tgt_tok.vocab_size,
            embedding_dim=int(base_cfg.get("embedding_dim", hp["embedding_dim"])),
            enc_units=int(base_cfg.get("encoder_units", hp["encoder_units"])),
            dec_units=int(base_cfg.get("decoder_units", hp["decoder_units"])),
            architecture=plan["architecture"],
            dropout_rate=float(base_cfg.get("dropout_rate", hp["dropout_rate"])),
        )
        base_src_len = int(base_cfg.get("src_seq_len", base_src_tok.max_len or src_enc_len))
        base_tgt_len = int(base_cfg.get("tgt_seq_len", max((base_tgt_tok.max_len or hp["max_target_len"]) - 1, 2)))
        base_model.build_model_graph(src_len=base_src_len, tgt_len=base_tgt_len)
        base_model.load_weights(str(base_dir / "model.weights.h5"))

        if (
            base_src_tok.vocab_size == src_tok.vocab_size
            and base_tgt_tok.vocab_size == tgt_tok.vocab_size
        ):
            target_model.set_weights(base_model.get_weights())
            transfer_stats = {
                "transferred_src_embeddings": src_tok.vocab_size,
                "transferred_tgt_embeddings": tgt_tok.vocab_size,
                "transferred_vocab_logits": tgt_tok.vocab_size,
            }
        else:
            transfer_stats = transfer_weights_with_vocab_growth(base_model, target_model)

    return target_model, transfer_stats


def _evaluate_checkpoint_on_df(
    translator: NeuralTranslator,
    df: pd.DataFrame,
) -> Dict:
    """Run SacreBLEU and quality metrics for a checkpoint on a held-out test DataFrame."""
    hypotheses: List[str] = []
    references: List[str] = []
    oov_token_total = 0
    src_token_total = 0
    non_degenerate_count = 0
    rows_out: List[Dict] = []

    for _, row in df.iterrows():
        src_text = str(row["English"])
        ref_text = str(row["Target_Language"])
        cat = str(row.get("Category", ""))
        res = translator.translate(src_text)
        hyp = res["translated_text"]

        hypotheses.append(hyp)
        references.append(ref_text)
        src_words = [t for t in res["source_tokens"] if t not in ("<SOS>", "<EOS>", "<PAD>")]
        src_token_total += len(src_words)
        oov_token_total += len(res["oov_tokens"])
        if not res["degenerate_output"] and hyp.strip():
            non_degenerate_count += 1

        rows_out.append(
            {
                "English": src_text,
                "Reference": ref_text,
                "Predicted": hyp,
                "Category": cat,
                "OOV_Tokens": ", ".join(res["oov_tokens"]),
                "OOV_Count": len(res["oov_tokens"]),
                "Degenerate": bool(res["degenerate_output"]),
            }
        )

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    bleu_1 = float(bleu.precisions[0]) if bleu.precisions else 0.0
    bleu_2 = float(bleu.precisions[1]) if len(bleu.precisions) > 1 else 0.0
    total = max(len(df), 1)
    oov_rate = round((oov_token_total / max(src_token_total, 1)) * 100.0, 2)

    return {
        "samples": int(len(df)),
        "corpus_bleu": round(float(bleu.score), 2),
        "bleu_1": round(bleu_1, 2),
        "bleu_2": round(bleu_2, 2),
        "brevity_penalty": round(float(bleu.bp), 4),
        "sacrebleu_signature": str(bleu),
        "oov_rate_percent": oov_rate,
        "valid_output_rate_percent": round((non_degenerate_count / total) * 100.0, 2),
        "rows": rows_out,
    }


def _evaluate_validation_loss_for_checkpoint(ckpt_dir: Path, target_lang: str, architecture: str, val_df: pd.DataFrame) -> Dict[str, float]:
    """Compute exact masked cross-entropy loss & token accuracy of a checkpoint on `val_df`."""
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    src_tok = VocabularyTokenizer.load(ckpt_dir / "source_tokenizer.json")
    tgt_tok = VocabularyTokenizer.load(ckpt_dir / "target_tokenizer.json")
    src_tok.max_len = int(cfg.get("src_seq_len", cfg.get("max_source_len", src_tok.max_len or 24)))
    tgt_tok.max_len = int(cfg.get("tgt_seq_len", max(int(cfg.get("max_target_len", 28)) - 1, 2))) + 1

    enc_in, dec_in, dec_tgt = prepare_teacher_forcing_tensors(
        val_df["English"].astype(str).tolist(),
        val_df["Target_Language"].astype(str).tolist(),
        src_tok,
        tgt_tok,
    )

    model = Seq2SeqNMT(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        embedding_dim=int(cfg.get("embedding_dim", 128)),
        enc_units=int(cfg.get("encoder_units", 192)),
        dec_units=int(cfg.get("decoder_units", 192)),
        architecture=architecture,
        dropout_rate=float(cfg.get("dropout_rate", 0.2)),
    )
    model.build_model_graph(src_len=enc_in.shape[1], tgt_len=dec_in.shape[1])
    model.load_weights(str(ckpt_dir / "model.weights.h5"))
    model.compile(
        loss=masked_sparse_categorical_crossentropy,
        metrics=[masked_token_accuracy],
    )
    val_loss, val_acc = model.evaluate((enc_in, dec_in), dec_tgt, batch_size=32, verbose=0)
    return {"val_loss": round(float(val_loss), 4), "val_accuracy": round(float(val_acc), 4)}


def generate_finetuning_plots(
    out_dir: Path,
    target_lang: str,
    architecture: str,
    history_dict: Dict[str, List[float]],
    comparison_payload: Dict,
) -> Dict[str, str]:
    """Create training/validation loss curves and Original vs Fine-tuned bar comparison charts."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history_dict.get("loss", [])) + 1))
    orig_val_loss = comparison_payload["validation"]["original"]["val_loss"]

    # 1. Training & Validation Loss + Token Accuracy Curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2, color="#7957FF")
    axes[0].plot(epochs, history_dict["val_loss"], label="Validation Loss", linewidth=2, color="#22D3EE")
    axes[0].axhline(orig_val_loss, linestyle="--", color="#F59E0B", linewidth=1.6, label=f"Original Val Loss ({orig_val_loss:.2f})")
    axes[0].set_title(f"{target_lang.upper()} {architecture.title()} Fine-Tuning Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Masked Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    train_acc = history_dict.get("masked_token_accuracy", [])
    val_acc = history_dict.get("val_masked_token_accuracy", [])
    if train_acc and val_acc:
        axes[1].plot(epochs, train_acc, label="Train Token Accuracy", linewidth=2, color="#10B981")
        axes[1].plot(epochs, val_acc, label="Val Token Accuracy", linewidth=2, color="#3B82F6")
    axes[1].set_title(f"{target_lang.upper()} {architecture.title()} Token Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Masked Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    loss_plot_path = plots_dir / "training_validation_loss.png"
    fig.savefig(loss_plot_path, dpi=150)
    plt.close(fig)

    # 2. Original vs Fine-tuned Comparison Chart
    fig2, ax2 = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ft_orig = comparison_payload["travel_test"]["original"]
    ft_new = comparison_payload["travel_test"]["finetuned"]

    metrics_names = ["Corpus BLEU", "BLEU-1", "BLEU-2"]
    orig_vals = [ft_orig["corpus_bleu"], ft_orig["bleu_1"], ft_orig["bleu_2"]]
    new_vals = [ft_new["corpus_bleu"], ft_new["bleu_1"], ft_new["bleu_2"]]
    x = np.arange(len(metrics_names))
    w = 0.35
    ax2[0].bar(x - w / 2, orig_vals, width=w, label="Original Model", color="#94A3B8")
    ax2[0].bar(x + w / 2, new_vals, width=w, label="Fine-Tuned Model", color="#7957FF")
    ax2[0].set_xticks(x)
    ax2[0].set_xticklabels(metrics_names)
    ax2[0].set_ylabel("SacreBLEU Score")
    ax2[0].set_title("Travel-Domain Test BLEU Comparison")
    ax2[0].grid(axis="y", alpha=0.25)
    ax2[0].legend()

    val_labels = ["Original Val Loss", "Fine-Tuned Val Loss"]
    val_scores = [
        comparison_payload["validation"]["original"]["val_loss"],
        comparison_payload["validation"]["finetuned"]["val_loss"],
    ]
    ax2[1].bar(val_labels, val_scores, color=["#F59E0B", "#22D3EE"], width=0.5)
    ax2[1].set_ylabel("Masked Cross-Entropy Loss (Lower is Better)")
    ax2[1].set_title("Validation Loss Comparison")
    ax2[1].grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    comp_plot_path = plots_dir / "original_vs_finetuned_comparison.png"
    fig2.savefig(comp_plot_path, dpi=150)
    plt.close(fig2)

    return {
        "loss_curve_plot": str(loss_plot_path),
        "comparison_plot": str(comp_plot_path),
    }


def evaluate_and_compare_finetuned(
    target_lang: str,
    architecture: str,
    base_ckpt_dir: Path,
    finetuned_ckpt_dir: Path,
    dataset_dir: Path,
) -> Dict:
    """Evaluate Original vs Fine-tuned checkpoints on identical validation & test datasets."""
    val_df = pd.read_csv(dataset_dir / "validation.csv")
    ft_test_df = pd.read_csv(dataset_dir / "test.csv")
    proc_test_path = PROCESSED_DATASETS_DIR / target_lang / "test.csv"
    proc_test_df = pd.read_csv(proc_test_path) if proc_test_path.exists() else None

    orig_val = _evaluate_validation_loss_for_checkpoint(base_ckpt_dir, target_lang, architecture, val_df)
    ft_val = _evaluate_validation_loss_for_checkpoint(finetuned_ckpt_dir, target_lang, architecture, val_df)

    orig_translator = NeuralTranslator(target_lang=target_lang, architecture=architecture, ckpt_dir=base_ckpt_dir)
    ft_translator = NeuralTranslator(target_lang=target_lang, architecture=architecture, ckpt_dir=finetuned_ckpt_dir)

    orig_travel_eval = _evaluate_checkpoint_on_df(orig_translator, ft_test_df)
    ft_travel_eval = _evaluate_checkpoint_on_df(ft_translator, ft_test_df)

    proc_comparison = None
    if proc_test_df is not None:
        orig_proc_eval = _evaluate_checkpoint_on_df(orig_translator, proc_test_df)
        ft_proc_eval = _evaluate_checkpoint_on_df(ft_translator, proc_test_df)
        proc_comparison = {
            "test_path": str(proc_test_path),
            "original": {k: v for k, v in orig_proc_eval.items() if k != "rows"},
            "finetuned": {k: v for k, v in ft_proc_eval.items() if k != "rows"},
        }

    # Build paired sample translation comparison (prefer diverse travel categories)
    sample_comparisons: List[Dict] = []
    seen_cats = set()
    paired_rows = list(zip(orig_travel_eval["rows"], ft_travel_eval["rows"]))
    # First pick one representative per category, then fill up to 20 samples
    prioritized = []
    remainder = []
    for orig_r, ft_r in paired_rows:
        cat = ft_r["Category"]
        if cat not in seen_cats:
            seen_cats.add(cat)
            prioritized.append((orig_r, ft_r))
        else:
            remainder.append((orig_r, ft_r))
    for orig_r, ft_r in (prioritized + remainder)[:20]:
        sample_comparisons.append(
            {
                "category": ft_r["Category"],
                "english": ft_r["English"],
                "reference": ft_r["Reference"],
                "original_predicted": orig_r["Predicted"],
                "finetuned_predicted": ft_r["Predicted"],
                "original_oov": orig_r["OOV_Tokens"],
                "finetuned_oov": ft_r["OOV_Tokens"],
            }
        )

    # Write predictions CSV + standard evaluation.json in fine-tuned checkpoint directory
    with (finetuned_ckpt_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["English", "Reference", "Predicted", "Category", "OOV_Tokens", "OOV_Count", "Degenerate"]
        )
        writer.writeheader()
        writer.writerows(ft_travel_eval["rows"])

    # Real objective promotion gate:
    # Fine-tuned model passes evaluation if it lowers validation loss AND achieves equal/higher travel BLEU
    val_loss_improved = ft_val["val_loss"] < orig_val["val_loss"]
    bleu_improved = ft_travel_eval["corpus_bleu"] > orig_travel_eval["corpus_bleu"]
    bleu_non_regressing = ft_travel_eval["corpus_bleu"] >= orig_travel_eval["corpus_bleu"]
    passed_evaluation = bool(val_loss_improved and bleu_non_regressing)

    comparison_payload = {
        "language": target_lang,
        "architecture": architecture,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_dir": str(dataset_dir),
        "base_checkpoint_dir": str(base_ckpt_dir),
        "finetuned_checkpoint_dir": str(finetuned_ckpt_dir),
        "passed_evaluation": passed_evaluation,
        "gate_checks": {
            "val_loss_improved": val_loss_improved,
            "travel_bleu_improved": bleu_improved,
            "val_loss_delta": round(ft_val["val_loss"] - orig_val["val_loss"], 4),
            "travel_bleu_delta": round(ft_travel_eval["corpus_bleu"] - orig_travel_eval["corpus_bleu"], 2),
        },
        "validation": {
            "original": orig_val,
            "finetuned": ft_val,
        },
        "travel_test": {
            "test_path": str(dataset_dir / "test.csv"),
            "original": {k: v for k, v in orig_travel_eval.items() if k != "rows"},
            "finetuned": {k: v for k, v in ft_travel_eval.items() if k != "rows"},
        },
        "processed_test": proc_comparison,
        "sample_translations": sample_comparisons,
    }

    (finetuned_ckpt_dir / "evaluation_comparison.json").write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (finetuned_ckpt_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "language": target_lang,
                "architecture": f"{architecture}_finetuned",
                "test_samples": ft_travel_eval["samples"],
                "corpus_bleu": ft_travel_eval["corpus_bleu"],
                "bleu_1": ft_travel_eval["bleu_1"],
                "bleu_2": ft_travel_eval["bleu_2"],
                "brevity_penalty": ft_travel_eval["brevity_penalty"],
                "sacrebleu_signature": ft_travel_eval["sacrebleu_signature"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return comparison_payload


def dry_run_finetune(
    target_lang: str,
    architecture: str = "bahdanau",
    extend_vocab: bool = True,
    output_dir: Optional[Path] = None,
    dataset_dir: Optional[Path] = None,
    dataset_choice: str = "processed",
) -> Dict:
    """Validate dataset preparation, tensor encoding, and base weight transfer without training."""
    prepared = prepare_finetune_plan(
        target_lang=target_lang,
        architecture=architecture,
        extend_vocab=extend_vocab,
        output_dir=output_dir,
        dataset_dir=dataset_dir,
        dataset_choice=dataset_choice,
    )
    model, transfer_stats = build_initialized_finetune_model(prepared)

    sample_train = prepared["train_df"].head(4)
    enc_in, dec_in, dec_tgt = prepare_teacher_forcing_tensors(
        sample_train["English"].astype(str).tolist(),
        sample_train["Target_Language"].astype(str).tolist(),
        prepared["src_tok"],
        prepared["tgt_tok"],
    )
    logits = model((enc_in, dec_in), training=False)
    sample_loss = float(masked_sparse_categorical_crossentropy(dec_tgt, logits).numpy())
    sample_acc = float(masked_token_accuracy(dec_tgt, logits).numpy())

    return {
        "status": "dry_run_ok",
        "plan": prepared["plan"],
        "weight_transfer": transfer_stats,
        "smoke_forward": {
            "enc_shape": list(enc_in.shape),
            "dec_shape": list(dec_in.shape),
            "logits_shape": list(logits.shape),
            "initial_masked_loss": round(sample_loss, 4),
            "initial_masked_accuracy": round(sample_acc, 4),
        },
    }


def finetune_model(
    target_lang: str,
    architecture: str = "bahdanau",
    extend_vocab: bool = True,
    min_freq: int = 1,
    learning_rate: float = 5e-4,
    epochs: int = 50,
    batch_size: int = 16,
    patience: int = 10,
    output_dir: Optional[Path] = None,
    allow_overwrite_base: bool = False,
    dataset_dir: Optional[Path] = None,
    dataset_choice: str = "finetune",
    seed: int = 42,
) -> Dict:
    """Run fine-tuning on the target dataset and evaluate Original vs Fine-tuned checkpoints."""
    tf.keras.utils.set_random_seed(seed)
    prepared = prepare_finetune_plan(
        target_lang=target_lang,
        architecture=architecture,
        extend_vocab=extend_vocab,
        min_freq=min_freq,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        output_dir=output_dir,
        allow_overwrite_base=allow_overwrite_base,
        dataset_dir=dataset_dir,
        dataset_choice=dataset_choice,
    )

    model, transfer_stats = build_initialized_finetune_model(prepared)
    src_tok: VocabularyTokenizer = prepared["src_tok"]
    tgt_tok: VocabularyTokenizer = prepared["tgt_tok"]
    train_df = prepared["train_df"]
    val_df = prepared["val_df"]
    out_dir: Path = prepared["output_dir"]
    hp = prepared["plan"]["hyperparameters"]

    train_enc, train_dec_in, train_dec_tgt = prepare_teacher_forcing_tensors(
        train_df["English"].astype(str).tolist(),
        train_df["Target_Language"].astype(str).tolist(),
        src_tok,
        tgt_tok,
    )
    val_enc, val_dec_in, val_dec_tgt = prepare_teacher_forcing_tensors(
        val_df["English"].astype(str).tolist(),
        val_df["Target_Language"].astype(str).tolist(),
        src_tok,
        tgt_tok,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.weights.h5"

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=masked_sparse_categorical_crossentropy,
        metrics=[masked_token_accuracy],
    )

    callbacks = [
        _LearningRateTracker(),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(weights_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=5e-5,
            verbose=1,
        ),
    ]

    started_at = time.time()
    history_obj = model.fit(
        x=(train_enc, train_dec_in),
        y=train_dec_tgt,
        validation_data=((val_enc, val_dec_in), val_dec_tgt),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    elapsed_sec = round(time.time() - started_at, 2)

    model.save_weights(str(weights_path))
    src_tok.save(out_dir / "source_tokenizer.json")
    tgt_tok.save(out_dir / "target_tokenizer.json")

    config_payload = {
        "target_lang": target_lang,
        "architecture": architecture,
        "embedding_dim": hp["embedding_dim"],
        "encoder_units": hp["encoder_units"],
        "decoder_units": hp["decoder_units"],
        "dropout_rate": hp["dropout_rate"],
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "early_stopping_patience": patience,
        "max_source_len": hp["max_source_len"],
        "max_target_len": hp["max_target_len"],
        "min_word_freq": min_freq,
        "seed": seed,
        "src_vocab_size": src_tok.vocab_size,
        "tgt_vocab_size": tgt_tok.vocab_size,
        "src_seq_len": int(train_enc.shape[1]),
        "tgt_seq_len": int(train_dec_in.shape[1]),
        "init_mode": prepared["plan"]["init_mode"],
        "dataset_dir": str(prepared["dataset_dir"]),
        "weight_transfer": transfer_stats,
    }
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    history_dict = {k: [float(v) for v in vals] for k, vals in history_obj.history.items()}
    (out_dir / "history.json").write_text(json.dumps(history_dict, indent=2), encoding="utf-8")

    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    meta_payload = {
        "target_lang": target_lang,
        "architecture": f"{architecture}_finetuned",
        "base_architecture": architecture,
        "init_mode": prepared["plan"]["init_mode"],
        "embedding_dim": hp["embedding_dim"],
        "encoder_units": hp["encoder_units"],
        "decoder_units": hp["decoder_units"],
        "batch_size": batch_size,
        "initial_learning_rate": learning_rate,
        "dropout_rate": hp["dropout_rate"],
        "epochs_requested": epochs,
        "epochs_completed": len(history_dict["loss"]),
        "best_epoch": best_epoch,
        "best_train_loss": float(history_dict["loss"][best_epoch - 1]),
        "best_val_loss": float(history_dict["val_loss"][best_epoch - 1]),
        "final_val_accuracy": float(history_dict.get("val_masked_token_accuracy", [0.0])[best_epoch - 1]),
        "train_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "src_vocab_size": src_tok.vocab_size,
        "tgt_vocab_size": tgt_tok.vocab_size,
        "total_parameters": int(model.count_params()),
        "training_seconds": elapsed_sec,
        "dataset_dir": str(prepared["dataset_dir"]),
    }
    (out_dir / "training_metadata.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    comparison = evaluate_and_compare_finetuned(
        target_lang=target_lang,
        architecture=architecture,
        base_ckpt_dir=prepared["base_ckpt_dir"] or (CHECKPOINTS_DIR / target_lang / architecture),
        finetuned_ckpt_dir=out_dir,
        dataset_dir=prepared["dataset_dir"],
    )
    plots = generate_finetuning_plots(
        out_dir=out_dir,
        target_lang=target_lang,
        architecture=architecture,
        history_dict=history_dict,
        comparison_payload=comparison,
    )
    comparison["plots"] = plots
    (out_dir / "evaluation_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="SafarSetu Option A Fine-Tuning Pipeline & Evaluator")
    parser.add_argument("--lang", default="hi", help="Target language code (hi, pa, bn, ta, te, mr)")
    parser.add_argument("--arch", default="bahdanau", choices=AVAILABLE_ARCHITECTURES)
    parser.add_argument("--dataset", default="finetune", choices=["finetune", "processed"])
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate shapes/vocab/weights without training")
    parser.add_argument("--preserve-vocab", action="store_true", help="Reuse base vocabulary without adding new tokens")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial fine-tuning learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Max fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-overwrite-base", action="store_true")
    args = parser.parse_args()

    extend_vocab = not args.preserve_vocab
    if args.dry_run:
        result = dry_run_finetune(
            target_lang=args.lang,
            architecture=args.arch,
            extend_vocab=extend_vocab,
            output_dir=args.output_dir,
            dataset_dir=args.dataset_dir,
            dataset_choice=args.dataset,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    comparison = finetune_model(
        target_lang=args.lang,
        architecture=args.arch,
        extend_vocab=extend_vocab,
        min_freq=args.min_freq,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        output_dir=args.output_dir,
        allow_overwrite_base=args.allow_overwrite_base,
        dataset_dir=args.dataset_dir,
        dataset_choice=args.dataset,
    )
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
