"""
Test suite for the ViT MC-Dropout Inference API.

Run with:
    pytest tests/ -v

Requirements:
    pip install pytest pytest-asyncio httpx Pillow
"""

import io
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# ── Fixtures ───────────────────────────────────────────────────────────────────


def _make_png_bytes(width: int = 224, height: int = 224, color: tuple = (128, 64, 32)) -> bytes:
    """Generate a minimal valid PNG image in memory."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 224, height: int = 224) -> bytes:
    """Generate a minimal valid JPEG image in memory."""
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def mock_engine():
    """Patch the inference engine so tests run without downloading the real model."""
    from app.schemas import PredictionResponse, RiskLevel

    mock = MagicMock()
    mock.is_ready = True
    mock.mc_samples = 20
    mock.device = "cpu"
    mock.predict.return_value = PredictionResponse(
        prediction="tabby, tabby cat",
        confidence=0.87,
        uncertainty=0.043,
        risk_level=RiskLevel.LOW,
    )
    # batch returns a list
    mock.predict_batch.return_value = [mock.predict.return_value]
    return mock


@pytest.fixture(scope="module")
def client(mock_engine) -> Generator:
    """Create a TestClient with the model engine mocked out."""
    with patch("app.model.engine", mock_engine), \
         patch("app.main.engine", mock_engine):
        from app.main import app
        with TestClient(app) as c:
            yield c


# ── Health endpoint ────────────────────────────────────────────────────────────


class TestHealthEndpoint:
    def test_health_returns_200(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client: TestClient):
        data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert isinstance(data["mc_samples"], int)
        assert isinstance(data["device"], str)

    def test_health_model_not_loaded(self, mock_engine):
        """When model is not ready, status should be 'degraded'."""
        mock_engine.is_ready = False
        with patch("app.main.engine", mock_engine):
            from app.main import app
            with TestClient(app) as c:
                data = c.get("/health").json()
                assert data["status"] == "degraded"
                assert data["model_loaded"] is False
        mock_engine.is_ready = True  # restore


# ── /predict endpoint ──────────────────────────────────────────────────────────


class TestPredictEndpoint:
    def test_predict_png_returns_200(self, client: TestClient):
        resp = client.post(
            "/predict",
            files={"file": ("test.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 200

    def test_predict_jpeg_returns_200(self, client: TestClient):
        resp = client.post(
            "/predict",
            files={"file": ("test.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200

    def test_predict_response_schema(self, client: TestClient):
        data = client.post(
            "/predict",
            files={"file": ("test.png", _make_png_bytes(), "image/png")},
        ).json()
        assert "prediction" in data
        assert "confidence" in data
        assert "uncertainty" in data
        assert "risk_level" in data

    def test_predict_confidence_bounds(self, client: TestClient):
        data = client.post(
            "/predict",
            files={"file": ("test.png", _make_png_bytes(), "image/png")},
        ).json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_risk_level_valid(self, client: TestClient):
        data = client.post(
            "/predict",
            files={"file": ("test.png", _make_png_bytes(), "image/png")},
        ).json()
        assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH")

    def test_predict_invalid_file_type(self, client: TestClient):
        resp = client.post(
            "/predict",
            files={"file": ("doc.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert resp.status_code == 422

    def test_predict_corrupt_image(self, client: TestClient):
        resp = client.post(
            "/predict",
            files={"file": ("corrupt.png", b"\x00\x01\x02 not an image", "image/png")},
        )
        assert resp.status_code == 422

    def test_predict_no_file(self, client: TestClient):
        resp = client.post("/predict")
        assert resp.status_code == 422

    def test_predict_oversized_file(self, client: TestClient):
        """Files exceeding 10 MB should be rejected with 422."""
        big = b"\xff" * (11 * 1024 * 1024)
        resp = client.post(
            "/predict",
            files={"file": ("big.png", big, "image/png")},
        )
        assert resp.status_code == 422

    def test_predict_model_failure(self, mock_engine, client: TestClient):
        """If the engine raises, the API should return 503."""
        original = mock_engine.predict.return_value
        mock_engine.predict.side_effect = RuntimeError("GPU OOM")
        try:
            resp = client.post(
                "/predict",
                files={"file": ("test.png", _make_png_bytes(), "image/png")},
            )
            assert resp.status_code == 503
        finally:
            mock_engine.predict.side_effect = None
            mock_engine.predict.return_value = original


# ── /predict/batch endpoint ────────────────────────────────────────────────────


class TestBatchPredictEndpoint:
    def test_batch_returns_200(self, client: TestClient):
        resp = client.post(
            "/predict/batch",
            files=[
                ("files", ("a.png", _make_png_bytes(), "image/png")),
                ("files", ("b.png", _make_png_bytes(color=(10, 20, 30)), "image/png")),
            ],
        )
        assert resp.status_code == 200

    def test_batch_response_schema(self, client: TestClient):
        data = client.post(
            "/predict/batch",
            files=[("files", ("a.png", _make_png_bytes(), "image/png"))],
        ).json()
        assert "results" in data
        assert "total" in data
        assert "successful" in data
        assert "failed" in data

    def test_batch_counts(self, client: TestClient):
        data = client.post(
            "/predict/batch",
            files=[
                ("files", ("a.png", _make_png_bytes(), "image/png")),
                ("files", ("b.png", _make_png_bytes(), "image/png")),
            ],
        ).json()
        assert data["total"] == 2

    def test_batch_no_files(self, client: TestClient):
        resp = client.post("/predict/batch")
        assert resp.status_code == 422


# ── Utility unit tests ─────────────────────────────────────────────────────────


class TestUncertaintyUtils:
    def test_classify_risk_low(self):
        from app.utils import classify_risk
        from app.schemas import RiskLevel
        assert classify_risk(0.05) == RiskLevel.LOW

    def test_classify_risk_medium(self):
        from app.utils import classify_risk
        from app.schemas import RiskLevel
        assert classify_risk(0.15) == RiskLevel.MEDIUM

    def test_classify_risk_high(self):
        from app.utils import classify_risk
        from app.schemas import RiskLevel
        assert classify_risk(0.30) == RiskLevel.HIGH

    def test_classify_risk_boundary_low_medium(self):
        from app.utils import classify_risk
        from app.schemas import RiskLevel
        assert classify_risk(0.10) == RiskLevel.MEDIUM

    def test_classify_risk_boundary_medium_high(self):
        from app.utils import classify_risk
        from app.schemas import RiskLevel
        assert classify_risk(0.25) == RiskLevel.HIGH

    def test_normalize_uncertainty_range(self):
        import torch
        from app.utils import normalize_uncertainty, compute_entropy
        import torch.nn.functional as F

        logits = torch.randn(1000)
        probs = F.softmax(logits, dim=0)
        entropy = compute_entropy(probs)
        norm = normalize_uncertainty(entropy, num_classes=1000)
        assert 0.0 <= norm <= 1.0

    def test_aggregate_mc_samples_shape(self):
        import torch
        from app.utils import aggregate_mc_samples

        N, C = 20, 1000
        logits = torch.randn(N, C)
        mean_probs, entropy, variance = aggregate_mc_samples(logits)
        assert mean_probs.shape == (C,)
        assert isinstance(entropy, float)
        assert isinstance(variance, float)

    def test_validate_valid_png(self):
        from app.utils import validate_and_load_image
        img = validate_and_load_image(_make_png_bytes(), "image/png")
        assert img.mode == "RGB"

    def test_validate_invalid_bytes(self):
        from app.utils import validate_and_load_image, InvalidImageError
        with pytest.raises(InvalidImageError):
            validate_and_load_image(b"not an image", "image/png")

    def test_validate_bad_content_type(self):
        from app.utils import validate_and_load_image, InvalidImageError
        with pytest.raises(InvalidImageError):
            validate_and_load_image(_make_png_bytes(), "application/pdf")
