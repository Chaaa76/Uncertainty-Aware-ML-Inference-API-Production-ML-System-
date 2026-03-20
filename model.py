"""
ViT model loading and Monte Carlo Dropout inference engine.

Design notes
------------
* We load ``google/vit-base-patch16-224`` via HuggingFace transformers.
* MC Dropout is achieved by calling ``model.train()`` **only** on the
  attention-dropout / hidden-dropout sub-modules so that BatchNorm statistics
  remain frozen, while we force ``torch.no_grad()`` to skip gradient tracking.
* A single ``ViTInferenceEngine`` instance is created at startup and shared
  across all requests (thread-safe read-only after init).
"""

import logging
import os
from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

from app.utils import aggregate_mc_samples, classify_risk, normalize_uncertainty
from app.schemas import PredictionResponse

logger = logging.getLogger(__name__)

# ── Configuration (can be overridden via environment variables) ────────────────
MODEL_NAME: str = os.getenv("VIT_MODEL_NAME", "google/vit-base-patch16-224")
MC_SAMPLES: int = int(os.getenv("MC_SAMPLES", "20"))
DEVICE_OVERRIDE: Optional[str] = os.getenv("DEVICE", None)  # "cpu" | "cuda" | None


def _resolve_device() -> torch.device:
    if DEVICE_OVERRIDE:
        return torch.device(DEVICE_OVERRIDE)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── MC Dropout context manager ─────────────────────────────────────────────────

@contextmanager
def mc_dropout_mode(model: nn.Module):
    """
    Context manager that enables dropout layers while keeping the rest of the
    model in eval mode.  Restores the original training state on exit.
    """
    original_states: List[Tuple[nn.Module, bool]] = []

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            original_states.append((module, module.training))
            module.train()  # Enable dropout

    try:
        yield model
    finally:
        for module, was_training in original_states:
            module.training = was_training


# ── Inference engine ───────────────────────────────────────────────────────────

class ViTInferenceEngine:
    """
    Wraps a pretrained ViT model and exposes a ``predict`` method that performs
    N stochastic forward passes (MC Dropout) to estimate predictive uncertainty.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        mc_samples: int = MC_SAMPLES,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_name = model_name
        self.mc_samples = mc_samples
        self.device = device or _resolve_device()
        self._model: Optional[ViTForImageClassification] = None
        self._processor: Optional[ViTImageProcessor] = None
        self._is_ready: bool = False

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Download (or load from cache) the model and processor."""
        logger.info("Loading ViT model '%s' on device '%s'…", self.model_name, self.device)

        self._processor = ViTImageProcessor.from_pretrained(self.model_name)
        self._model = ViTForImageClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()  # Default to eval; dropout re-enabled per-request

        self._is_ready = True
        num_classes = self._model.config.num_labels
        logger.info(
            "Model ready. Classes: %d | MC samples: %d | Device: %s",
            num_classes,
            self.mc_samples,
            self.device,
        )

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def num_classes(self) -> int:
        if self._model is None:
            raise RuntimeError("Model not loaded.")
        return self._model.config.num_labels

    # ── Core inference ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def _single_pass(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run one forward pass and return logits of shape (B, C)."""
        outputs = self._model(pixel_values=pixel_values)
        return outputs.logits  # (B, C)

    def predict(self, image: Image.Image) -> PredictionResponse:
        """
        Run MC Dropout inference on a single PIL image.

        Steps:
          1. Pre-process image → pixel tensor.
          2. Perform ``mc_samples`` stochastic forward passes under MC Dropout.
          3. Aggregate logits → mean probs, entropy, variance.
          4. Build and return a ``PredictionResponse``.

        Args:
            image: RGB PIL Image.

        Returns:
            PredictionResponse with prediction, confidence, uncertainty, risk_level.
        """
        if not self._is_ready or self._model is None or self._processor is None:
            raise RuntimeError("Model is not loaded. Call engine.load() first.")

        # ── Pre-process ──────────────────────────────────────────────────────
        inputs = self._processor(images=image, return_tensors="pt")
        pixel_values: torch.Tensor = inputs["pixel_values"].to(self.device)  # (1, 3, H, W)

        # ── MC Dropout forward passes ────────────────────────────────────────
        all_logits: List[torch.Tensor] = []

        with mc_dropout_mode(self._model):
            for _ in range(self.mc_samples):
                logits = self._single_pass(pixel_values)   # (1, C)
                all_logits.append(logits.squeeze(0).cpu()) # (C,)

        stacked = torch.stack(all_logits, dim=0)  # (N, C)

        # ── Aggregate ────────────────────────────────────────────────────────
        mean_probs, entropy, _variance = aggregate_mc_samples(stacked)
        uncertainty = normalize_uncertainty(entropy, self.num_classes)

        predicted_idx: int = int(mean_probs.argmax().item())
        confidence: float = float(mean_probs[predicted_idx].item())
        label: str = self._model.config.id2label[predicted_idx]
        risk = classify_risk(uncertainty)

        return PredictionResponse(
            prediction=label,
            confidence=round(confidence, 6),
            uncertainty=round(uncertainty, 6),
            risk_level=risk,
        )

    def predict_batch(self, images: List[Image.Image]) -> List[PredictionResponse]:
        """
        Run inference over a batch of PIL images.

        Each image is processed independently so that per-image uncertainty
        estimates remain accurate.  For a large batch you could batch the
        forward passes; keeping it simple here prioritises correctness.

        Args:
            images: List of RGB PIL Images.

        Returns:
            List of PredictionResponse objects in the same order.
        """
        return [self.predict(img) for img in images]


# ── Module-level singleton (populated by lifespan handler in main.py) ──────────
engine: ViTInferenceEngine = ViTInferenceEngine()
