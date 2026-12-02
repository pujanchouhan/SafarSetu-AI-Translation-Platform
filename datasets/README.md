# SafarSetu Parallel Datasets

## Sources & Licensing

1. **Curated Travel & Emergency Parallel Corpus (`datasets/raw/en_<lang>_travel.csv`)**
   - Authored specifically for tourist, migrant-worker, medical, police, emergency, hotel, transportation, direction, restaurant, and shopping communication across India.
   - Phrasebook entries in `datasets/raw/phrasebook_multilingual.json` cover Hindi (`hi`), Punjabi (`pa`), Bengali (`bn`), Tamil (`ta`), Telugu (`te`), and Marathi (`mr`) with Romanized transliterations.

2. **AI4Bharat IN22-Conv (`ai4bharat/IN22-Conv`, Gated Dataset via Hugging Face Auth)**
   - Conversational multi-way parallel benchmark extracted for all 6 SafarSetu languages (`hin_Deva`, `pan_Guru`, `ben_Beng`, `tam_Taml`, `tel_Telu`, `mar_Deva`) into `datasets/raw/external/en_<lang>_in22conv.csv` using `ml/data/fetch_in22_conv.py`.

3. **AI4Bharat Samanantar (`ai4bharat/samanantar`, License: `CC-BY-NC-4.0`)**
   - Filtered short conversational/general sentences (3–11 source words, 3–14 target words, NFC-normalized, Indic script verified, URLs/noise removed) used to extend `hi`, `ta`, and `te` in `datasets/raw/external/en_<lang>_ai4bharat.csv`.

4. **Helsinki-NLP OPUS-100 (`Helsinki-NLP/opus-100`, Open Public Corpora)**
   - Filtered short parallel sentences (excluding UI/software strings and noisy tokens, Indic script verified) used to extend `pa`, `bn`, and `mr` in `datasets/raw/external/en_<lang>_ai4bharat.csv`.

## Final Merged & Validated Dataset Counts (`datasets/processed/dataset_stats.json`)

| Language | Code | Total Verified | Train | Validation | Test | Duplicates Removed |
|---|---|---:|---:|---:|---:|---:|
| Hindi | `hi` | 2,818 | 2,254 | 282 | 282 | 2 |
| Punjabi | `pa` | 2,368 | 1,894 | 237 | 237 | 1 |
| Tamil | `ta` | 2,260 | 1,807 | 227 | 226 | 0 |
| Bengali | `bn` | 2,244 | 1,794 | 225 | 225 | 0 |
| Marathi | `mr` | 2,244 | 1,794 | 225 | 225 | 0 |
| Telugu | `te` | 2,119 | 1,695 | 212 | 212 | 0 |

## Format & Validation
Every CSV uses `English,Target_Language,Category`. Run:
```bash
python ml/data/fetch_in22_conv.py --lang all
python ml/data/dataset_builder.py --lang all
python scripts/validate_dataset.py
```
This enforces NFC normalization, non-empty fields, target Indic script block verification, no English-in-target rows, deduplication, and 80% / 10% / 10% train/validation/test splits under `datasets/processed/<lang>/`.
