"""SacreBLEU evaluation, CSV/JSON experiment export, and attention matrix extraction."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sacrebleu

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.config.model_config import (
    AVAILABLE_ARCHITECTURES,
    CHECKPOINTS_DIR,
    PROCESSED_DATASETS_DIR,
)
from ml.inference.translator import NeuralTranslator


def evaluate_architecture(lang_code: str, architecture: str, max_samples: int = 200) -> Dict:
    """Evaluate a trained checkpoint on the held-out test set using SacreBLEU."""
    test_path = PROCESSED_DATASETS_DIR / lang_code / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    translator = NeuralTranslator(target_lang=lang_code, architecture=architecture)
    test_df = pd.read_csv(test_path).head(max_samples)

    hypotheses: List[str] = []
    references: List[str] = []
    sample_translations: List[Dict] = []
    prediction_rows: List[Dict] = []

    for _, row in test_df.iterrows():
        src_text = str(row["English"])
        ref_text = str(row["Target_Language"])
        category = str(row["Category"])

        result = translator.translate(src_text)
        hyp_text = result["translated_text"]

        hypotheses.append(hyp_text)
        references.append(ref_text)
        prediction_rows.append(
            {
                "English": src_text,
                "Reference": ref_text,
                "Predicted": hyp_text,
                "Category": category,
                "OOV_Count": len(result["oov_tokens"]),
            }
        )

        if len(sample_translations) < 20:
            sample_translations.append(
                {
                    "english": src_text,
                    "reference": ref_text,
                    "predicted": hyp_text,
                    "category": category,
                    "oov_tokens": result["oov_tokens"],
                    "source_tokens": result["source_tokens"],
                    "target_tokens": result["target_tokens"],
                    "attention_matrix": result["attention_matrix"],
                }
            )

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    bleu_1 = float(bleu.precisions[0]) if bleu.precisions else 0.0
    bleu_2 = float(bleu.precisions[1]) if len(bleu.precisions) > 1 else 0.0

    ckpt_dir = CHECKPOINTS_DIR / lang_code / architecture
    eval_payload = {
        "language": lang_code,
        "architecture": architecture,
        "test_samples": len(test_df),
        "corpus_bleu": round(float(bleu.score), 2),
        "bleu_1": round(bleu_1, 2),
        "bleu_2": round(bleu_2, 2),
        "brevity_penalty": round(float(bleu.bp), 4),
        "sacrebleu_signature": str(bleu),
        "sample_translations": sample_translations,
    }
    (ckpt_dir / "evaluation.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (ckpt_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["English", "Reference", "Predicted", "Category", "OOV_Count"]
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    return eval_payload


def generate_plots(lang_code: str, comparison: Dict) -> None:
    """Save loss curve and BLEU comparison charts with Matplotlib."""
    plots_dir = CHECKPOINTS_DIR / lang_code / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    for arch in AVAILABLE_ARCHITECTURES:
        hist_path = CHECKPOINTS_DIR / lang_code / arch / "history.json"
        if hist_path.exists():
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            epochs = range(1, len(hist["loss"]) + 1)
            plt.plot(epochs, hist["val_loss"], label=f"{arch.title()} Val Loss", linewidth=2)
    plt.title(f"SafarSetu ({lang_code.upper()}) Validation Loss by Architecture")
    plt.xlabel("Epoch")
    plt.ylabel("Masked Cross-Entropy Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "validation_loss_comparison.png", dpi=150)
    plt.close()

    archs = []
    corpus_scores = []
    bleu1_scores = []
    for arch, data in comparison.get("models", {}).items():
        archs.append(arch.title())
        corpus_scores.append(data["corpus_bleu"])
        bleu1_scores.append(data["bleu_1"])

    if archs:
        x = range(len(archs))
        width = 0.35
        plt.figure(figsize=(8, 4.5))
        plt.bar([i - width / 2 for i in x], corpus_scores, width=width, label="Corpus BLEU")
        plt.bar([i + width / 2 for i in x], bleu1_scores, width=width, label="BLEU-1")
        plt.xticks(list(x), archs)
        plt.ylabel("SacreBLEU Score")
        plt.title(f"SafarSetu ({lang_code.upper()}) Model Comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "bleu_comparison.png", dpi=150)
        plt.close()


def evaluate_all_models(lang_code: str = "hi") -> Dict:
    """Evaluate all trained architectures for a language and write JSON + CSV experiment reports."""
    models_summary: Dict[str, Dict] = {}
    csv_rows: List[Dict] = []

    for arch in AVAILABLE_ARCHITECTURES:
        weights_path = CHECKPOINTS_DIR / lang_code / arch / "model.weights.h5"
        if weights_path.exists():
            eval_res = evaluate_architecture(lang_code, arch)
            meta_path = CHECKPOINTS_DIR / lang_code / arch / "training_metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            row = {
                "language": lang_code,
                "architecture": arch,
                "corpus_bleu": eval_res["corpus_bleu"],
                "bleu_1": eval_res["bleu_1"],
                "bleu_2": eval_res["bleu_2"],
                "test_samples": eval_res["test_samples"],
                "best_train_loss": round(float(meta.get("best_train_loss", 0.0)), 4),
                "best_val_loss": round(float(meta.get("best_val_loss", 0.0)), 4),
                "epochs_completed": meta.get("epochs_completed"),
                "best_epoch": meta.get("best_epoch"),
                "embedding_dim": meta.get("embedding_dim"),
                "encoder_units": meta.get("encoder_units"),
                "decoder_units": meta.get("decoder_units"),
                "batch_size": meta.get("batch_size"),
                "learning_rate": meta.get("learning_rate"),
                "total_parameters": meta.get("total_parameters"),
                "training_seconds": meta.get("training_seconds"),
            }
            models_summary[arch] = {k: v for k, v in row.items() if k not in ("language", "architecture")}
            csv_rows.append(row)

    comparison = {"language": lang_code, "models": models_summary}
    out_dir = CHECKPOINTS_DIR / lang_code
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    if csv_rows:
        with (out_dir / "experiment_results.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    generate_plots(lang_code, comparison)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SafarSetu NMT models with SacreBLEU.")
    parser.add_argument("--lang", default="hi")
    parser.add_argument("--arch", default="all", choices=["all", *AVAILABLE_ARCHITECTURES])
    args = parser.parse_args()

    if args.arch == "all":
        res = evaluate_all_models(args.lang)
    else:
        res = evaluate_architecture(args.lang, args.arch)
    print(json.dumps(res, ensure_ascii=False, indent=2))
