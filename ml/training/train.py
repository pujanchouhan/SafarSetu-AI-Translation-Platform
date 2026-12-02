"""Training pipeline for SafarSetu Seq2Seq models (Baseline, Bahdanau, Luong)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import (
    AVAILABLE_ARCHITECTURES,
    CHECKPOINTS_DIR,
    NMTConfig,
    PROCESSED_DATASETS_DIR,
)
from ml.models.seq2seq import (
    Seq2SeqNMT,
    masked_sparse_categorical_crossentropy,
    masked_token_accuracy,
)
from ml.preprocessing.tokenizer import VocabularyTokenizer


class _TrainingProgressCallback(tf.keras.callbacks.Callback):
    """Forwards epoch metrics to an optional background job progress callback."""

    def __init__(self, total_epochs: int, callback_fn: Optional[Callable] = None):
        super().__init__()
        self.total_epochs = total_epochs
        self.callback_fn = callback_fn

    def on_epoch_end(self, epoch, logs=None):
        if self.callback_fn and logs is not None:
            clean_logs = {k: float(v) for k, v in logs.items()}
            self.callback_fn(epoch + 1, self.total_epochs, clean_logs)


def prepare_teacher_forcing_tensors(
    src_texts: List[str],
    tgt_texts: List[str],
    src_tok: VocabularyTokenizer,
    tgt_tok: VocabularyTokenizer,
):
    """Encode source and target pairs into teacher-forcing tensors."""
    enc_inputs = src_tok.encode_padded(src_texts, add_sos_eos=True)
    tgt_padded = tgt_tok.encode_padded(tgt_texts, add_sos_eos=True)
    dec_inputs = tgt_padded[:, :-1]
    dec_targets = tgt_padded[:, 1:]
    return enc_inputs, dec_inputs, dec_targets


def train_model(
    config: NMTConfig,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
) -> Dict:
    """Train a single Seq2Seq NMT architecture and persist weights, tokenizers, and metadata."""
    tf.keras.utils.set_random_seed(config.seed)

    lang_dir = PROCESSED_DATASETS_DIR / config.target_lang
    train_path = lang_dir / "train.csv"
    val_path = lang_dir / "validation.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Processed dataset splits not found in {lang_dir}. Run ml/data/dataset_builder.py first."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    effective_min_freq = config.min_word_freq

    src_tok = VocabularyTokenizer(
        is_source=True, min_freq=effective_min_freq, max_len=config.max_source_len
    ).fit(train_df["English"].tolist())
    tgt_tok = VocabularyTokenizer(
        is_source=False, min_freq=effective_min_freq, max_len=config.max_target_len
    ).fit(train_df["Target_Language"].tolist())

    train_enc, train_dec_in, train_dec_tgt = prepare_teacher_forcing_tensors(
        train_df["English"].tolist(),
        train_df["Target_Language"].tolist(),
        src_tok,
        tgt_tok,
    )
    val_enc, val_dec_in, val_dec_tgt = prepare_teacher_forcing_tensors(
        val_df["English"].tolist(),
        val_df["Target_Language"].tolist(),
        src_tok,
        tgt_tok,
    )

    ckpt_dir = CHECKPOINTS_DIR / config.target_lang / config.architecture
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model.weights.h5"

    model = Seq2SeqNMT(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        embedding_dim=config.embedding_dim,
        enc_units=config.encoder_units,
        dec_units=config.decoder_units,
        architecture=config.architecture,
        dropout_rate=config.dropout_rate,
    )
    model.build_model_graph(src_len=train_enc.shape[1], tgt_len=train_dec_in.shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate, clipnorm=1.0),
        loss=masked_sparse_categorical_crossentropy,
        metrics=[masked_token_accuracy],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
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
            patience=5,
            min_lr=1e-4,
            verbose=0,
        ),
    ]
    if progress_callback is not None:
        callbacks.append(_TrainingProgressCallback(config.epochs, progress_callback))

    started_at = time.time()
    history_obj = model.fit(
        x=(train_enc, train_dec_in),
        y=train_dec_tgt,
        validation_data=((val_enc, val_dec_in), val_dec_tgt),
        batch_size=config.batch_size,
        epochs=config.epochs,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    elapsed_sec = round(time.time() - started_at, 2)

    model.save_weights(str(weights_path))
    src_tok.save(ckpt_dir / "source_tokenizer.json")
    tgt_tok.save(ckpt_dir / "target_tokenizer.json")

    config_payload = config.to_dict()
    config_payload["effective_min_word_freq"] = effective_min_freq
    config_payload["src_vocab_size"] = src_tok.vocab_size
    config_payload["tgt_vocab_size"] = tgt_tok.vocab_size
    config_payload["src_seq_len"] = int(train_enc.shape[1])
    config_payload["tgt_seq_len"] = int(train_dec_in.shape[1])
    (ckpt_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    history_dict = {
        k: [float(v) for v in vals] for k, vals in history_obj.history.items()
    }
    (ckpt_dir / "history.json").write_text(
        json.dumps(history_dict, indent=2), encoding="utf-8"
    )

    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    metadata = {
        "target_lang": config.target_lang,
        "architecture": config.architecture,
        "embedding_dim": config.embedding_dim,
        "encoder_units": config.encoder_units,
        "decoder_units": config.decoder_units,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "dropout_rate": config.dropout_rate,
        "effective_min_word_freq": effective_min_freq,
        "epochs_requested": config.epochs,
        "epochs_completed": len(history_dict["loss"]),
        "best_epoch": best_epoch,
        "best_train_loss": float(history_dict["loss"][best_epoch - 1]),
        "best_val_loss": float(history_dict["val_loss"][best_epoch - 1]),
        "final_train_accuracy": float(
            history_dict.get("masked_token_accuracy", [0.0])[best_epoch - 1]
        ),
        "final_val_accuracy": float(
            history_dict.get("val_masked_token_accuracy", [0.0])[best_epoch - 1]
        ),
        "train_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "src_vocab_size": src_tok.vocab_size,
        "tgt_vocab_size": tgt_tok.vocab_size,
        "total_parameters": int(model.count_params()),
        "training_seconds": elapsed_sec,
        "trained_at_epoch_time": int(time.time()),
    }
    (ckpt_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SafarSetu NMT models.")
    parser.add_argument("--lang", default="hi", help="Target language code (e.g. hi, pa, bn, ta, te, mr)")
    parser.add_argument(
        "--arch",
        default="all",
        choices=["all", *AVAILABLE_ARCHITECTURES],
        help="Architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--units", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--min-freq", type=int, default=1)
    args = parser.parse_args()

    archs = list(AVAILABLE_ARCHITECTURES) if args.arch == "all" else [args.arch]
    results = {}
    for arch in archs:
        print(f"\n=== Training {args.lang} [{arch}] ===")
        cfg = NMTConfig(
            target_lang=args.lang,
            architecture=arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            embedding_dim=args.embedding_dim,
            encoder_units=args.units,
            decoder_units=args.units,
            learning_rate=args.lr,
            min_word_freq=args.min_freq,
        )
        results[arch] = train_model(cfg)
    print(json.dumps(results, indent=2))
