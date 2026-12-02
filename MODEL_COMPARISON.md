# SafarSetu — Original vs Fine-Tuned Model Comparison Report

All metrics below come directly from actual TensorFlow/SacreBLEU evaluations stored in [ml/checkpoints/hi/bahdanau_finetuned/evaluation_comparison.json](ml/checkpoints/hi/bahdanau_finetuned/evaluation_comparison.json).

## 1. Quantitative Metrics Summary (Hindi — `hi` / `bahdanau`)

| Metric | Original (`hi/bahdanau`) | Fine-Tuned (`hi/bahdanau_finetuned`) | Delta |
| :--- | :---: | :---: | :---: |
| **Validation Masked Loss** (`datasets/finetune/hi/validation.csv`, 190 pairs) | `5.3556` | **`5.2409`** | **`-0.1147`** |
| **Validation Token Accuracy** (`validation.csv`) | `0.1939` | **`0.2735`** | **`+0.0796`** |
| **Travel Test Corpus BLEU** (`datasets/finetune/hi/test.csv`, 191 pairs) | `0.11` | **`1.06`** | **`+0.95`** |
| **Travel Test BLEU-1** (`test.csv`) | `13.13` | **`18.93`** | **`+5.80`** |
| **Travel Test BLEU-2** (`test.csv`) | `0.06` | **`3.37`** | **`+3.31`** |
| **Travel Test Brevity Penalty** (`test.csv`) | `0.6234` | **`0.8169`** | `+0.1935` |
| **Travel Test Source OOV Rate** (`test.csv`) | `11.20%` | **`6.73%`** | **`-4.47%`** |
| **Processed General Test Corpus BLEU** (`datasets/processed/hi/test.csv`, 282 pairs) | `0.12` | **`0.47`** | **`+0.35`** |
| **Processed Test BLEU-2** (`282 pairs`) | `0.14` | **`1.81`** | **`+1.67`** |
| **Processed Test Source OOV Rate** (`282 pairs`) | `16.76%` | **`10.94%`** | **`-5.82%`** |

- **Promotion Gate Result**: `passed_evaluation: true` (`val_loss_improved: true`, `travel_bleu_improved: true`).

## 2. Training Configuration & Convergence
- **Initialization**: Warm-start from `ml/checkpoints/hi/bahdanau/model.weights.h5` (`warm_start_extend_vocab`: 2,004 → 2,904 English vocab, 2,302 → 3,235 Hindi vocab; 2,745,699 total parameters).
- **Schedule & Optimization**: Initial LR `0.0007`, batch size `16`, gradient clipping `clipnorm=1.0`, `ReduceLROnPlateau(factor=0.5, patience=4, min_lr=5e-5)`, `EarlyStopping(patience=10, restore_best_weights=True)`.
- **Observed Run**: Early stopping triggered at Epoch `14`, restoring best weights from Epoch `4` (`best_train_loss=4.4447`, `best_val_loss=5.2050`, training time `142.83s`).
- **Visualization Plots**:
  - ![Training and Validation Loss](ml/checkpoints/hi/bahdanau_finetuned/plots/training_validation_loss.png)
  - ![Original vs Fine-Tuned Comparison](ml/checkpoints/hi/bahdanau_finetuned/plots/original_vs_finetuned_comparison.png)

## 3. Sample Translation Comparisons (`datasets/finetune/hi/test.csv`)

| Category | English Input | Reference Hindi | Original Prediction | Fine-Tuned Prediction |
| :--- | :--- | :--- | :--- | :--- |
| **Hotels** | `Is parking available near the hotel?` | `क्या होटल के पास पार्किंग उपलब्ध है?` | `क्या मुझे में के है।` | `क्या आप पास कहाँ है?` |
| **General** | `Please close the window.` | `कृपया खिड़की बंद कर दीजिए।` | `क्या में के है।` | `कृपया मुझे एक दीजिए।` |
| **Restaurants** | `Please give me a fork.` | `कृपया मुझे एक काँटा दीजिए।` | `क्या में के में है।` | `कृपया मुझे एक लिए दीजिए।` |
| **Greetings** | `Please come inside.` | `कृपया अंदर आइए।` | `क्या में है।` | `कृपया मुझे।` |
| **Restaurants** | `Ganga is longest whereas Brahmaputra is the largest in terms of it's waterflow.` | `गंगा सबसे लंबी है...` | `क्या मुझे में के में के में है।` | `क्या आप के लिए पानी के लिए पानी में लिए है।` |
| **Railway Stations** | `I lost my train ticket.` | `मेरा ट्रेन का टिकट खो गया है।` | `क्या में के में है।` | `मुझे एक लिए बहुत नहीं है।` |

## 4. Honest Assessment & Limitations
- **What Improved**: Fine-tuning reduced validation cross-entropy loss (`5.3556 → 5.2409`), raised validation token accuracy (`19.39% → 27.35%`), increased travel-domain Corpus BLEU from `0.11` to `1.06` (`BLEU-1: 13.13 → 18.93`, `BLEU-2: 0.06 → 3.37`), improved general test BLEU (`0.12 → 0.47`), cut OOV rate by ~40%, and replaced repetitive baseline stubs (`क्या में के में है।`) with sentence-type-aware Hindi structures (`कृपया ... दीजिए।`, `क्या आप ... है?`, `नहीं है।`).
- **Remaining Limitations**: Word-level Seq2Seq LSTM with ~1.35k training sentences and 192 hidden units still struggles with exact rare-noun generation (`fork`, `ticket`, `dosas`) and begins memorizing training phrasing after Epoch 4. Therefore, SafarSetu retains both the original checkpoint as fallback and the curated `PhrasebookService` safety net for critical travel and emergency phrases.
