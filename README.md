# 🧠 NeuralBrief AI

**An end-to-end AI platform for intelligent document summarization** — fine-tuned transformer models, a multi-model FastAPI backend, and a Streamlit frontend, built incrementally with tests at every layer.

> **Status: active build, Phases 1–4 of 17 complete.** This README describes exactly what's implemented and runnable today, and what's still on the roadmap. See [Roadmap](#roadmap) below — nothing in this repo is a placeholder or a stub.

---

## Table of Contents

- [What's actually built right now](#whats-actually-built-right-now)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## What's actually built right now

- **Fine-tuning pipeline** (`training/`) for T5-small on the SAMSum dialogue dataset — upgraded from a basic notebook into a config-driven script with ROUGE-based evaluation during training, early stopping, checkpointing, cosine LR scheduling, and a `--quick` smoke-test mode.
- **Multi-model summarization service** (`backend/app/services/model_service.py`) — a single interface over 5 registered models (fine-tuned T5, Flan-T5, BART-large-CNN, DistilBART, PEGASUS), each declared in `model_registry.yaml`. Handles length modes (short/medium/detailed/bullet), style modes (executive/technical/academic/business — gated to instruction-tuned models only, since asking BART or PEGASUS to change "tone" isn't something those architectures can actually do), and an LRU cache so multiple large checkpoints don't blow up memory.
- **FastAPI backend** (`backend/app/`) — `/health`, `/models`, `/summarize`, with Pydantic-validated request/response schemas and auto-generated Swagger docs at `/docs`.
- **Streamlit frontend** (`frontend/streamlit_app.py`) — live model/length/style selectors driven from the API (not hardcoded), inference metadata display, download as `.txt`/`.json`, session history and analytics views, dark mode.
- **23 automated tests** across the model service and the API layer (unit tests with mocked model loading + FastAPI `TestClient` integration tests) — all passing.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit Frontend] -->|REST/JSON| API[FastAPI Backend]
    API --> SVC[SummarizationService]
    SVC -->|lazy load, LRU cache| MODELS[(T5 / Flan-T5 / BART /\nDistilBART / PEGASUS)]
    TRAIN[training/train.py] -->|fine-tunes| T5CKPT[(saved_models/\nt5_small_samsum)]
    T5CKPT --> MODELS
```

Routers stay thin (HTTP concerns only); all summarization logic lives in the service layer, which is what the test suite targets directly.

## Tech stack

| Layer | Technology |
|---|---|
| Models | PyTorch, Hugging Face Transformers (T5, Flan-T5, BART, DistilBART, PEGASUS) |
| Training | `Seq2SeqTrainer`, `evaluate`/`rouge_score`, TensorBoard |
| Backend | FastAPI, Pydantic v2, Uvicorn |
| Frontend | Streamlit |
| Config | YAML (model registry, training config), Pydantic Settings (`.env`) |
| Testing | pytest, FastAPI `TestClient` |

## Project structure

```
neuralbrief-ai/
├── training/
│   ├── train.py                    # Seq2SeqTrainer-based fine-tuning script
│   ├── data_preprocessing.py       # cleaning + tokenization (datasets-backed)
│   └── config/training_config.yaml
│
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app + router registration
│   │   ├── config.py               # Pydantic Settings
│   │   ├── dependencies.py         # SummarizationService singleton
│   │   ├── routers/                # health.py, models.py, summarize.py
│   │   ├── services/model_service.py
│   │   └── models/schemas.py       # request/response Pydantic models
│   ├── config/model_registry.yaml
│   ├── tests/                      # test_model_service.py, test_api.py
│   └── .env.example
│
├── frontend/
│   └── streamlit_app.py
│
└── requirements.txt
```

*(Folders like `ingestion/`, `rag/`, `database/`, `deployment/` exist in the architecture doc but aren't populated yet — see [Roadmap](#roadmap).)*

## Getting started

### 1. Clone and install

```bash
git clone <your-repo-url>
cd neuralbrief-ai
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Fine-tune the T5 model

If you don't have a checkpoint at `backend/saved_models/t5_small_samsum` yet:

```bash
cd training
python train.py --config config/training_config.yaml --quick   # ~1-2 min smoke test first
python train.py --config config/training_config.yaml            # full run — CPU: expect hours
```

Or skip this and use a pretrained model instead — set `DEFAULT_MODEL=bart_large_cnn` (or any other registry key) in `backend/.env`.

### 3. Run the backend

```bash
cd backend
cp .env.example .env            # edit if needed
uvicorn app.main:app --reload --port 8000
```

Swagger docs: **http://localhost:8000/docs**

### 4. Run the frontend

In a second terminal:

```bash
cd frontend
export NEURALBRIEF_API_URL=http://localhost:8000    # Windows: set NEURALBRIEF_API_URL=...
streamlit run streamlit_app.py
```

Opens at **http://localhost:8501**.

## API reference

### `GET /health`
```json
{"status": "ok", "app_name": "NeuralBrief AI", "environment": "development"}
```

### `GET /models`
Returns every registered model, including whether it supports style modes.

### `POST /summarize`
```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Amanda: I baked cookies. Do you want some? Jerry: Sure, thanks!",
    "model_key": "t5_samsum_finetuned",
    "length_mode": "short"
  }'
```

| Status | Meaning |
|---|---|
| `200` | Success |
| `404` | Unknown `model_key` |
| `400` | `style_mode` requested on a non-instruction-tuned model |
| `422` | Empty text / unknown `length_mode` |

## Testing

```bash
cd backend
pytest tests/ -v
```

23 tests covering: model registry parsing, input validation, prompt construction, LRU cache eviction, bullet-point formatting, and full API request/response behavior (mocked model layer — no network/model download needed to run the suite).

## Known limitations

Being upfront about these rather than hiding them:

- **Style modes only work on Flan-T5.** The other four models were never instruction-tuned, so they can't follow a "make this executive-toned" instruction — the API returns a `400` rather than silently ignoring the request.
- **No long-document chunking yet.** Input beyond a model's max token limit is truncated, and the frontend surfaces a warning when this happens — it doesn't fail silently, but it also doesn't yet summarize the full document.
- **History/analytics are session-only** (in-memory in Streamlit) until the auth + MongoDB phase lands.
- **File upload, URL summarization, Whisper meeting transcription, and RAG Q&A are not implemented yet** — the frontend has visible-but-disabled controls for these with tooltips explaining why, instead of dead buttons that do nothing.
- Training was done and tested on **CPU only**; a full 6-epoch run on 4,000 examples takes several hours. A GPU (Colab/Kaggle/cloud) is recommended for retraining at scale.

## Roadmap

| Phase | Status | Deliverable |
|---|---|---|
| 1 | ✅ Done | Architecture, tech decisions, folder structure |
| 2 | ✅ Done | Upgraded training pipeline |
| 3 | ✅ Done | Multi-model `model_service.py` |
| 4 | ✅ Done | FastAPI backend + Streamlit frontend |
| 5 | ⏳ Next | Multi-format ingestion (PDF/DOCX/TXT/CSV/URL) → `/upload` |
| 6 | Planned | Whisper meeting transcription + action items |
| 7 | Planned | Research paper structured extraction |
| 8 | Planned | RAG Q&A (FAISS + sentence-transformers) |
| 9 | Planned | Explainability (sentence importance, keyword highlighting) |
| 10 | Planned | Auth (JWT) + MongoDB (users, history, bookmarks) |
| 11 | Planned | Analytics service backing the dashboard |
| 12 | Planned | Model optimization (quantization, ONNX) with benchmarks |
| 13 | Planned | Docker + docker-compose + GitHub Actions CI |
| 14 | Planned | Full test suite (integration, model tests) |
| 15 | Planned | Deployment guide (Render/Railway/AWS EC2) |

## License

MIT — see `LICENSE`.