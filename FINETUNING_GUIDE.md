# SafarSetu — Option A Fine-Tuning Guide

## Overview
SafarSetu uses **Option A: Fine-Tuning the Existing Seq2Seq NMT Model** without replacing the Encoder–Decoder architecture or overwriting original checkpoints.

- **Architecture Preserved**: `Seq2SeqNMT` ([ml/models/seq2seq.py](ml/models/seq2seq.py))
  - **Encoder** ([ml/models/encoder.py](ml/models/encoder.py)): `Embedding(128, mask_zero=True)` → `Dropout(0.2)` → `LSTM(192, return_sequences=True, return_state=True)`
  - **Decoder** ([ml/models/decoder.py](ml/models/decoder.py)): `Embedding(128)` → `Dropout(0.2)` → `LSTM(192)` → `BahdanauAttention(192)` ([ml/models/attention.py](ml/models/attention.py)) → `Dense(tgt_vocab_size)`
  - **Teacher Forcing**: `dec_inputs = tgt[:, :-1]`, `dec_targets = tgt[:, 1:]` via `prepare_teacher_forcing_tensors()` in [ml/training/train.py](ml/training/train.py)
  - **Loss & Decoding**: `masked_sparse_categorical_crossentropy` (ignores `<PAD>=0`) and `greedy_decode()` with premature `<EOS>` prevention, `<UNK>` penalty, and repetition suppression.

## Dataset Preparation
Curated travel & daily-communication fine-tuning pairs live in:
- Raw domain additions: [datasets/raw/en_hi_travel_finetune.csv](datasets/raw/en_hi_travel_finetune.csv) (railway stations, transportation/airports, hospitals, emergencies, hotels, directions, food, shopping, daily communication)
- Dataset builder: [ml/data/prepare_finetune_dataset.py](ml/data/prepare_finetune_dataset.py)
- Generated splits ([datasets/finetune/hi/stats.json](datasets/finetune/hi/stats.json)):
  - `datasets/finetune/hi/train.csv`: **1,348** pairs
  - `datasets/finetune/hi/validation.csv`: **190** pairs
  - `datasets/finetune/hi/test.csv`: **191** pairs
  - **Zero test leakage**: Normalized English sentences overlapping `datasets/processed/hi/test.csv` (57 rows) or `datasets/finetune/hi/test.csv` are excluded from `train.csv` and `validation.csv`.

## Vocabulary Compatibility & Weight Transfer
Implemented in [ml/training/finetune.py](ml/training/finetune.py):
1. Loads the original checkpoint from `ml/checkpoints/hi/bahdanau/`.
2. Preserves all base token indices (`0 .. 2003` English, `0 .. 2301` Hindi) 1-to-1 (`extend_vocabulary()`, or exact reuse via `--preserve-vocab`).
3. Appends new domain tokens (`+900` source → `2,904`, `+933` target → `3,235`), reducing validation source OOV from **10.33%** to **6.17%**.
4. Transfers `encoder.lstm`, `decoder.lstm`, `decoder.attention` weights identically and copies embedding & `vocab_projection` weight slices (`[0:base_vocab]`) via `transfer_weights_with_vocab_growth()`.
5. Never overwrites baseline checkpoints unless `--allow-overwrite-base` is explicitly supplied; writes fine-tuned artifacts to `ml/checkpoints/hi/bahdanau_finetuned/`.

## Checkpoint Locations
- **Original Baseline Backup (Preserved)**:
  - `ml/checkpoints/hi/bahdanau/` (`model.weights.h5`, `config.json`, `source_tokenizer.json`, `target_tokenizer.json`, `evaluation.json`, `training_metadata.json`)
- **Fine-Tuned Model**:
  - `ml/checkpoints/hi/bahdanau_finetuned/` (`model.weights.h5`, `config.json`, `source_tokenizer.json`, `target_tokenizer.json`, `history.json`, `training_metadata.json`, `evaluation.json`, `evaluation_comparison.json`, `predictions.csv`)
  - Loss & Comparison Plots:
    - `ml/checkpoints/hi/bahdanau_finetuned/plots/training_validation_loss.png`
    - `ml/checkpoints/hi/bahdanau_finetuned/plots/original_vs_finetuned_comparison.png`

## Switching Between Original and Fine-Tuned Models
The Flask backend ([backend/services/nmt_service.py](backend/services/nmt_service.py)) automatically promotes `bahdanau_finetuned` only when `evaluation_comparison.json` records `passed_evaluation: true` AND falls back to the original `bahdanau` checkpoint on any loading/inference error.

1. **Global toggle in `.env`**:
   - Use fine-tuned model (when evaluation passed): `USE_FINETUNED_MODELS=true`
   - Force original baseline globally: `USE_FINETUNED_MODELS=false`
2. **Per-request override via `/api/translate`**:
   - `"model": "bahdanau_finetuned"` — explicitly select fine-tuned checkpoint (falls back to original on error)
   - `"model": "bahdanau_original"` — explicitly force original baseline checkpoint
   - `"model": "auto"` or `"bahdanau"` — use fine-tuned checkpoint when active & passing evaluation, otherwise original
