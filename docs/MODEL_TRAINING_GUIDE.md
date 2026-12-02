# SafarSetu Model Training & Evaluation Guide

1. **Validate raw corpora**:
   ```bash
   python scripts/validate_dataset.py
   ```
   Ensures all rows have valid `English,Target_Language,Category` headers, contain genuine Indic Unicode script characters in `Target_Language`, and have no duplicates.

2. **Build processed train/validation/test splits**:
   ```bash
   python ml/data/dataset_builder.py --lang all
   ```
   Outputs stratified 80% / 10% / 10% CSV splits into `datasets/processed/<lang>/`.

3. **Train models**:
   ```bash
   python ml/training/train.py --lang hi --arch all --epochs 60 --batch-size 32
   ```
   Artifacts saved under `ml/checkpoints/<lang>/<arch>/`:
   - `model.weights.h5`
   - `source_tokenizer.json`
   - `target_tokenizer.json`
   - `config.json`
   - `history.json`
   - `training_metadata.json`

4. **Evaluate on held-out test set**:
   ```bash
   python ml/evaluation/evaluate.py --lang hi --arch all
   ```
   Computes SacreBLEU Corpus BLEU and BLEU-1/BLEU-2, exports real decoder attention matrices, and writes `evaluation.json`, `comparison.json`, and Matplotlib charts under `ml/checkpoints/<lang>/plots/`.
