"""
FastAPI application entrypoint for the ViT MC-Dropout inference API.

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Interactive docs available at:
    http://localhost:8000/docs   (Swagger UI)
    http://localhost:8000/redoc (ReDoc)
"""

import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.model import engine
from app.schemas import (
    BatchPredictionItem,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
)
from app.utils import InvalidImageError, validate_and_load_image

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan (replaces deprecated @app.on_event) ──────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model before the first request; clean up on shutdown."""
    logger.info("Starting up: loading ViT model…")
    engine.load()
    logger.info("Model loaded and ready.")
    yield
    logger.info("Shutting down.")


# ── App factory ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ViT MC-Dropout Inference API",
    description=(
        "A production-ready REST API that serves a **Vision Transformer (ViT)** "
        "model with **Monte Carlo Dropout** enabled at inference time to estimate "
        "predictive uncertainty.\n\n"
        "Each prediction includes:\n"
        "- `prediction` – the top-1 ImageNet class label\n"
        "- `confidence` – mean softmax probability\n"
        "- `uncertainty` – normalised predictive entropy across MC samples\n"
        "- `risk_level` – `LOW` / `MEDIUM` / `HIGH` based on uncertainty thresholds\n\n"
        "Model: `google/vit-base-patch16-224` | Default MC samples: 20"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (adjust origins for production) ──────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Exception handlers ─────────────────────────────────────────────────────────

@app.exception_handler(InvalidImageError)
async def invalid_image_handler(request, exc: InvalidImageError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            detail=str(exc),
            error_type="InvalidImageError",
        ).model_dump(),
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request, exc: RuntimeError):
    logger.exception("Runtime error during request: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            detail=str(exc),
            error_type="ModelError",
        ).model_dump(),
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Utility"],
)
async def health_check() -> HealthResponse:
    """
    Returns the current health status of the API and model loading state.
    """
    return HealthResponse(
        status="healthy" if engine.is_ready else "degraded",
        model_loaded=engine.is_ready,
        mc_samples=engine.mc_samples,
        device=str(engine.device),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Single-image prediction with uncertainty",
    tags=["Inference"],
    responses={
        200: {"description": "Prediction successful", "model": PredictionResponse},
        422: {"description": "Invalid image file", "model": ErrorResponse},
        503: {"description": "Model not ready or inference failure", "model": ErrorResponse},
    },
)
async def predict(
    file: UploadFile = File(
        ...,
        description="JPEG or PNG image file to classify. Max size: 10 MB.",
    ),
) -> PredictionResponse:
    """
    Classify a single image using MC-Dropout ViT inference.

    **Steps performed server-side:**
    1. Validate the uploaded file (type, size, decodability).
    2. Run **N stochastic forward passes** with dropout enabled.
    3. Aggregate outputs to compute mean prediction, confidence, and predictive entropy.
    4. Map entropy to a `risk_level` and return the full response.

    **Example cURL:**
    ```bash
    curl -X POST http://localhost:8000/predict \\
      -F "file=@/path/to/image.jpg"
    ```
    """
    raw = await file.read()

    try:
        image = validate_and_load_image(raw, content_type=file.content_type)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    try:
        result = engine.predict(image)
    except Exception as exc:
        logger.exception("Inference failed for file '%s': %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Inference failed: {exc}",
        ) from exc

    return result


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Batch image prediction with uncertainty",
    tags=["Inference"],
    responses={
        200: {"description": "Batch processing complete", "model": BatchPredictionResponse},
        400: {"description": "No files submitted"},
        503: {"description": "Model not ready", "model": ErrorResponse},
    },
)
async def predict_batch(
    files: List[UploadFile] = File(
        ...,
        description="One or more JPEG/PNG image files. Max 10 MB each.",
    ),
) -> BatchPredictionResponse:
    """
    Classify a batch of images in a single request.

    Each image is processed independently.  If one image fails validation or
    inference, the error is captured in that item's `error` field and processing
    continues for the remaining images.

    **Example cURL:**
    ```bash
    curl -X POST http://localhost:8000/predict/batch \\
      -F "files=@image1.jpg" \\
      -F "files=@image2.png"
    ```
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were submitted.",
        )

    results: List[BatchPredictionItem] = []
    successful = 0
    failed = 0

    for upload in files:
        filename = upload.filename or "unknown"
        raw = await upload.read()

        try:
            image = validate_and_load_image(raw, content_type=upload.content_type)
            prediction = engine.predict(image)
            results.append(
                BatchPredictionItem(
                    filename=filename,
                    prediction=prediction.prediction,
                    confidence=prediction.confidence,
                    uncertainty=prediction.uncertainty,
                    risk_level=prediction.risk_level,
                    error=None,
                )
            )
            successful += 1

        except (InvalidImageError, Exception) as exc:
            logger.warning("Failed to process '%s': %s", filename, exc)
            results.append(
                BatchPredictionItem(
                    filename=filename,
                    prediction="",
                    confidence=0.0,
                    uncertainty=0.0,
                    risk_level="HIGH",
                    error=str(exc),
                )
            )
            failed += 1

    return BatchPredictionResponse(
        results=results,
        total=len(files),
        successful=successful,
        failed=failed,
    )


# ── Root redirect ──────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "ViT MC-Dropout Inference API", "docs": "/docs"}
