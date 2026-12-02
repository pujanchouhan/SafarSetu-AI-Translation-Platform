# SafarSetu — AI-Powered Regional Indian Neural Machine Translator

> **Breaking Language Barriers, Connecting Journeys.**

SafarSetu is a full-stack AI travel communication platform built for tourists and migrant workers across India. It pairs a custom **Sequence-to-Sequence (Seq2Seq) LSTM Neural Machine Translation** engine (with **Bahdanau** and **Luong** attention mechanisms) with a **Flask REST API**, **MongoDB** persistence, **React + TypeScript + Tailwind CSS** SaaS frontend, **Web Speech API** voice translation, **SacreBLEU** evaluation, and an **offline-capable emergency phrasebook** with deterministic OOV fallback.

---

## Problem Statement

Tourists and migrant workers traveling across India frequently face language barriers during medical emergencies, police assistance, transportation, hotel check-ins, and daily interactions. General-purpose translators often fail offline or lack emergency-first workflows and regional transparency.

## Proposed Solution

SafarSetu provides:
- **Neural Machine Translation (Seq2Seq + Attention)**: Real TensorFlow/Keras Encoder–Decoder LSTM models trained on curated parallel travel corpora, supporting Baseline (no attention), Bahdanau Attention, and Luong Attention.
- **Honest Model Availability**: Displays exact trained neural model status per language (`hi`, `pa`, `bn`, `ta`, `te`, `mr`) instead of faking neural support where checkpoints are absent.
- **Curated Phrasebook Fallback**: Exact, normalized, and fuzzy phrasebook matching when out-of-vocabulary inputs occur or when a neural checkpoint is unavailable—always labeled transparently.
- **Emergency Assistant**: 6 accessible SOS action cards (Medical, Police, Ambulance, Lost Person, Accommodation, Transportation) with Indian helpline numbers (`112`, `100`, `108`, `1363`, `1091`), TTS audio playback, and offline LocalStorage caching.
- **Voice Translator**: Browser Web Speech API speech-to-text, animated sound-wave visualizer, and regional text-to-speech playback controls.
- **AI Model Analytics**: Training/validation loss curves, SacreBLEU comparisons, dataset statistics, and real decoder attention alignment heatmaps.

---

## System Architecture

```text
React + TypeScript Frontend (Vite, Tailwind, Framer Motion, Recharts)
        │  Axios + JWT Bearer Auth
        ▼
Flask REST API (backend/app.py)
   ├── /api/auth/*        ──► bcrypt + PyJWT + MongoDB (users)
   ├── /api/translate     ──► NMTService ──► TensorFlow Seq2Seq (hi, pa)
   │                                    └──► PhrasebookService Fallback (exact/norm/fuzzy)
   ├── /api/voice/*       ──► Local faster-whisper ASR + Web Speech + NMT
   ├── /api/training/*    ──► Async background NMT training jobs & experiments
   ├── /api/phrasebook    ──► Curated 6-language travel & emergency corpus
   ├── /api/emergency     ──► Grouped SOS cards + India helpline directory
   ├── /api/history       ──► MongoDB (translation_history)
   ├── /api/favorites     ──► MongoDB (favorites)
   └── /api/analytics     ──► Real training histories, SacreBLEU metrics, attention matrices
```

---

## Neural Machine Translation Architecture

```text
INPUT ENGLISH SENTENCE
        │
UNICODE NFC NORMALIZATION & TOKENIZATION (<SOS>, <EOS>, <UNK>, <PAD>)
        │
SOURCE VOCABULARY & WORD EMBEDDINGS
        │
LSTM ENCODER (hidden states h_1..h_T, final state)
        │
ATTENTION MECHANISM (Bahdanau Additive / Luong Multiplicative, pad-masked)
        │
LSTM DECODER + CONTEXT VECTOR + DENSE SOFTMAX PROJECTION
        │
GREEDY DECODING ──► OUTPUT REGIONAL SENTENCE + ATTENTION MATRIX
```

### Attention Variants Implemented
1. **Baseline Seq2Seq (`baseline`)**: Encoder final state initializes the Decoder LSTM directly without attention.
2. **Bahdanau Attention (`bahdanau`)**: Additive alignment network $e_{t,i} = v_a^\top \tanh(W_1 h_i + W_2 s_{t-1})$ computed prior to the decoder LSTM step, concatenating context $c_t$ with target embedding.
3. **Luong Attention (`luong`)**: Multiplicative general alignment $e_{t,i} = s_t^\top W_a h_i$ computed after the decoder LSTM step, combining $[c_t; s_t]$ through a $\tanh$ attentional layer.

---

## Dataset Information

- **Location**: `datasets/raw/`, `datasets/raw/external/`, and `datasets/processed/`
- **Format**: `English,Target_Language,Category`
- **Categories (10)**: Greetings, Directions, Transportation, Hotels, Restaurants, Medical, Police, Emergencies, Shopping, General communication.
- **Verified Parallel Corpora (Curated + AI4Bharat Samanantar `CC-BY-NC-4.0` + Helsinki-NLP OPUS-100)**:
  - **Hindi (`hi`)**: 1,325 verified pairs (1,059 train / 133 validation / 133 test)
  - **Punjabi (`pa`)**: 875 verified pairs (699 train / 88 validation / 88 test)
  - **Tamil (`ta`)**: 765 verified pairs (611 train / 77 validation / 77 test)
  - **Bengali (`bn`)**: 749 verified pairs (599 train / 75 validation / 75 test)
  - **Marathi (`mr`)**: 749 verified pairs (599 train / 75 validation / 75 test)
  - **Telugu (`te`)**: 624 verified pairs (498 train / 63 validation / 63 test)
  - `datasets/raw/phrasebook_multilingual.json`: Multilingual travel & emergency phrasebook covering all 6 languages with phonetic transliterations.
- **Fetching / Extending Corpora**:
  ```bash
  python ml/data/fetch_samanantar.py --lang all
  python ml/data/dataset_builder.py --lang all
  python scripts/validate_dataset.py
  ```
  See [datasets/README.md](datasets/README.md) for license details.

---

## Installation Instructions

### 1. Environment Setup
```bash
cd safarsetu
cp .env.example .env
```
Configure `MONGO_URI` (local MongoDB Community Server `mongodb://localhost:27017/`, MongoDB Atlas `mongodb+srv://...`, or Docker Compose `mongodb://mongodb:27017/`) and strong `SECRET_KEY` / `JWT_SECRET_KEY` values in `.env`. Set `ALLOW_MONGOMOCK_FALLBACK=false` in production to enforce persistent MongoDB storage; when `true` in local development, `/api/health` and the UI clearly display whether persistent MongoDB or temporary in-memory `mongomock` storage is active.

### 2. Local Whisper ASR (No API Key Required)
Audio uploads to `POST /api/voice/transcribe` use `faster-whisper` (`int8` on CPU) to transcribe `.wav`, `.mp3`, `.webm`, `.ogg`, `.m4a`, `.flac`, and `.mp4` clips (up to 15 MB) locally before passing the transcript into the NMT translator. Browser Web Speech API remains available as an instant alternative.

### 2. Backend & ML Dependencies
```bash
python -m pip install -r backend/requirements.txt
```

### 3. Frontend Dependencies
```bash
cd frontend
npm install
```

---

## Dataset Validation, Training & Evaluation

### Prepare & Validate Datasets
```bash
python ml/data/dataset_builder.py --lang all
python scripts/validate_dataset.py
```

### Train Seq2Seq Models
```bash
# Train all 3 architectures (baseline, bahdanau, luong) for Hindi
python ml/training/train.py --lang hi --arch all --epochs 60 --batch-size 32

# Train Bahdanau attention model for Punjabi
python ml/training/train.py --lang pa --arch bahdanau --epochs 60 --batch-size 16
```

### Evaluate with SacreBLEU
```bash
python ml/evaluation/evaluate.py --lang hi --arch all
python ml/evaluation/evaluate.py --lang pa --arch all
```
Evaluation saves structured `evaluation.json`, `comparison.json`, `experiment_results.csv`, and `predictions.csv` artifacts under `ml/checkpoints/<lang>/`.

### Interactive Training Dashboard
Open **Model Analytics → Model Training Dashboard** in the UI to configure hyperparameters (`epochs`, `batch_size`, `embedding_dim`, `units`, `learning_rate`), launch asynchronous background training jobs (`POST /api/training/jobs`), monitor real-time epoch loss curves, and compare Bahdanau vs Luong attention heatmaps side by side.

---

## Running the Application

### Backend (Flask)
```bash
python backend/app.py
```
Runs at `http://localhost:5000`.

### Frontend (React + Vite)
```bash
cd frontend
npm run dev
```
Runs at `http://localhost:5173` (with `/api` proxied to `http://127.0.0.1:5000`).

### Docker Compose (MongoDB + Backend + Frontend)
```bash
docker compose up --build
```

---

## API Documentation

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | Public | API status, DB mode, trained neural languages |
| `POST` | `/api/auth/register` | Public | Create user account (bcrypt + JWT) |
| `POST` | `/api/auth/login` | Public | Authenticate user and issue JWT |
| `POST` | `/api/auth/logout` | JWT | Confirm session logout |
| `GET` | `/api/auth/me` | JWT | Fetch authenticated user profile |
| `GET` | `/api/languages` | Public | List 6 languages with neural vs phrasebook status |
| `GET` | `/api/model/status` | Public | Detailed checkpoint metadata and evaluation status |
| `POST` | `/api/translate` | Optional JWT | Translate English text via NMT + OOV fallback |
| `POST` | `/api/voice/transcribe` | Optional JWT | Local `faster-whisper` audio upload ASR or Web Speech transcript + NMT |
| `GET` | `/api/voice/status` | Public | Local Whisper ASR model readiness and audio constraints |
| `POST` | `/api/training/jobs` | Public | Start asynchronous background NMT training + evaluation job |
| `GET` | `/api/training/jobs` | Public | Poll live training job epoch progress and loss history |
| `GET` | `/api/training/experiments` | Public | List saved SacreBLEU & hyperparameter experiment results |
| `GET` | `/api/phrasebook` | Public | Search/filter multilingual phrasebook |
| `GET` | `/api/emergency` | Public | 6 emergency SOS action groups + helplines |
| `GET` | `/api/history` | JWT | Search/filter MongoDB translation history |
| `POST` | `/api/history` | JWT | Save translation record |
| `DELETE` | `/api/history/<id>` | JWT | Delete single history record |
| `DELETE` | `/api/history` | JWT | Clear user translation history |
| `GET/POST/DELETE` | `/api/favorites` | JWT | Manage saved favorite phrases |
| `GET` | `/api/analytics` | Public | Training curves, SacreBLEU metrics, attention samples |
| `GET` | `/api/dashboard` | Optional JWT | Live MongoDB dashboard stats & charts |

---

## Automated Tests

```bash
pytest tests/ -v
```

---

## Future Enhancements

- Extend parallel training corpora for Bengali, Tamil, Telugu, and Marathi using AI4Bharat Samanantar / IndicTrans2 datasets.
- Add subword tokenization (SentencePiece / BPE) and beam search decoding to improve generalization on unseen compounds.
- Integrate server-side Whisper ASR for browsers without Web Speech Recognition support.
