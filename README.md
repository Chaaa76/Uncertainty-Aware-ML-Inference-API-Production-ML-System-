# ViT MC-Dropout Inference API

A **production-ready REST API** that serves a [Vision Transformer (ViT)](https://huggingface.co/google/vit-base-patch16-224) model with **Monte Carlo (MC) Dropout** enabled at inference time to estimate predictive uncertainty.

---

## Features

| Feature | Details |
|---|---|
| Model | `google/vit-base-patch16-224` (ImageNet-21k → ImageNet-1k) |
| Uncertainty estimation | Monte Carlo Dropout – N stochastic forward passes |
| Risk classification | LOW / MEDIUM / HIGH based on normalised entropy |
| Batch inference | `/predict/batch` accepts multiple images per request |
| Async | Full `async`/`await` FastAPI request handling |
| Validation | File type, size, and decodability checked before inference |
| Docs | Auto-generated Swagger UI at `/docs`, ReDoc at `/redoc` |
| Containerised | Multi-stage Dockerfile with non-root user |

---

## Project Structure

```
vit-inference-api/
├── app/
│   ├── __init__.py
│   ├── main.py        # FastAPI app + routes
│   ├── model.py       # ViT loading + MC Dropout engine
│   ├── schemas.py     # Pydantic request/response models
│   └── utils.py       # Uncertainty math + image validation
├── models/            # Drop custom weights here
├── tests/
│   └── test_api.py    # pytest test suite (mocked engine)
├── .env.example
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Model weights (~330 MB) are downloaded automatically from HuggingFace on first startup.

### 3. Open the docs

- Swagger UI → http://localhost:8000/docs
- ReDoc      → http://localhost:8000/redoc

---

## API Reference

### `GET /health`

Returns API + model status.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "mc_samples": 20,
  "device": "cpu"
}
```

---

### `POST /predict`

Classify a single image.

**Request** – `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | `UploadFile` | JPEG or PNG image (max 10 MB) |

**Response**

```json
{
  "prediction": "golden retriever",
  "confidence": 0.873412,
  "uncertainty": 0.041205,
  "risk_level": "LOW"
}
```

**cURL example**

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/dog.jpg"
```

---

### `POST /predict/batch`

Classify multiple images in a single request.

**Request** – `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `files` | `UploadFile[]` | One or more JPEG/PNG images |

**Response**

```json
{
  "results": [
    {
      "filename": "cat.jpg",
      "prediction": "tabby, tabby cat",
      "confidence": 0.912,
      "uncertainty": 0.032,
      "risk_level": "LOW",
      "error": null
    }
  ],
  "total": 1,
  "successful": 1,
  "failed": 0
}
```

---

## Configuration

Copy `.env.example` to `.env` and adjust:

| Variable | Default | Description |
|---|---|---|
| `VIT_MODEL_NAME` | `google/vit-base-patch16-224` | HuggingFace model identifier |
| `MC_SAMPLES` | `20` | Number of stochastic forward passes |
| `DEVICE` | auto | Force `cpu`, `cuda`, or `mps` |

---

## Risk Level Thresholds

Uncertainty is the normalised predictive entropy: `H / log(num_classes)` ∈ [0, 1].

| Risk Level | Uncertainty Range |
|---|---|
| `LOW` | < 0.10 |
| `MEDIUM` | 0.10 – 0.25 |
| `HIGH` | > 0.25 |

---

## How MC Dropout Works

```
Input Image
    │
    ▼
Pre-process (ViTImageProcessor)
    │
    ▼
┌─────────────────────────────┐
│  Repeat N times             │
│  ┌───────────────────────┐  │
│  │  ViT forward pass     │  │
│  │  (dropout ON)         │  │
│  │  → logits (1, C)      │  │
│  └───────────────────────┘  │
└─────────────────────────────┘
    │
    ▼  Stack → (N, C)
Softmax → probabilities (N, C)
    │
    ├── Mean  → confidence + top-1 class
    └── Entropy → normalised uncertainty → risk level
```

---

## Docker

```bash
# Build
docker build -t vit-api .

# Run
docker run -p 8000:8000 vit-api

# Pre-bake weights at build time (larger image, faster startup)
docker build --build-arg PREBAKE_MODEL=true -t vit-api-preloaded .
```

---

## Running Tests

```bash
pytest tests/ -v
```

Tests mock the inference engine, so they run without downloading the model.

---

## Performance Tips

- **GPU**: Set `DEVICE=cuda` for ~10× throughput improvement.
- **Reduce MC samples**: Lowering `MC_SAMPLES` to 10 halves latency with minimal accuracy loss.
- **Workers**: For CPU-only, `--workers 1` avoids PyTorch multiprocessing issues. Use a GPU-aware process manager otherwise.
- **Redis caching**: Hash the image bytes and cache `PredictionResponse` JSON in Redis to skip repeated inference on identical inputs (stub in `utils.py`).
