"""
Utility functions for uncertainty quantification and image validation.
"""

import io
import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from app.schemas import RiskLevel

logger = logging.getLogger(__name__)

# ── Risk thresholds ────────────────────────────────────────────────────────────
UNCERTAINTY_THRESHOLD_LOW: float = 0.1
UNCERTAINTY_THRESHOLD_MEDIUM: float = 0.25

# ── Accepted MIME types ────────────────────────────────────────────────────────
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


# ── Uncertainty helpers ────────────────────────────────────────────────────────

def compute_entropy(mean_probs: torch.Tensor) -> float:
    """
    Compute predictive entropy H[p] = -Σ p_c * log(p_c + ε).

    A higher entropy means the model's mean distribution is spread across many
    classes, indicating high uncertainty.

    Args:
        mean_probs: Averaged softmax probabilities across MC samples, shape (C,).

    Returns:
        Scalar entropy value (nats).
    """
    eps = 1e-8
    entropy: float = -torch.sum(mean_probs * torch.log(mean_probs + eps)).item()
    return float(entropy)


def compute_variance(all_probs: torch.Tensor) -> float:
    """
    Compute mean predictive variance across classes.

    Var[p] = E[p²] - (E[p])² averaged over all classes.

    Args:
        all_probs: Softmax probabilities from N forward passes, shape (N, C).

    Returns:
        Mean variance scalar.
    """
    variance = torch.var(all_probs, dim=0)  # (C,)
    mean_variance: float = variance.mean().item()
    return float(mean_variance)


def aggregate_mc_samples(
    all_logits: torch.Tensor,
) -> Tuple[torch.Tensor, float, float]:
    """
    Aggregate outputs from N stochastic forward passes.

    Args:
        all_logits: Raw logits stacked from N passes, shape (N, C).

    Returns:
        Tuple of:
          - mean_probs (C,): Averaged softmax probabilities.
          - entropy (float): Predictive entropy.
          - variance (float): Mean predictive variance.
    """
    all_probs = F.softmax(all_logits, dim=-1)  # (N, C)
    mean_probs = all_probs.mean(dim=0)          # (C,)
    entropy = compute_entropy(mean_probs)
    variance = compute_variance(all_probs)
    return mean_probs, entropy, variance


def classify_risk(uncertainty: float) -> RiskLevel:
    """
    Map an uncertainty value to a discrete risk level.

    Thresholds:
        LOW    : uncertainty < 0.10
        MEDIUM : 0.10 ≤ uncertainty < 0.25
        HIGH   : uncertainty ≥ 0.25

    Args:
        uncertainty: Scalar uncertainty score (entropy or variance).

    Returns:
        RiskLevel enum member.
    """
    if uncertainty < UNCERTAINTY_THRESHOLD_LOW:
        return RiskLevel.LOW
    elif uncertainty < UNCERTAINTY_THRESHOLD_MEDIUM:
        return RiskLevel.MEDIUM
    else:
        return RiskLevel.HIGH


# ── Image validation ───────────────────────────────────────────────────────────

class InvalidImageError(ValueError):
    """Raised when the uploaded file cannot be parsed as a valid image."""


def validate_and_load_image(raw_bytes: bytes, content_type: str | None = None) -> Image.Image:
    """
    Validate raw bytes and return a PIL Image.

    Checks:
      1. File size limit.
      2. Content-type allowlist (when provided).
      3. PIL can actually decode the bytes.
      4. Image mode is convertible to RGB.

    Args:
        raw_bytes: Raw file content.
        content_type: MIME type reported by the client (optional).

    Returns:
        PIL Image in RGB mode.

    Raises:
        InvalidImageError: On any validation failure.
    """
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise InvalidImageError(
            f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB."
        )

    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidImageError(
            f"Unsupported content type '{content_type}'. "
            f"Allowed types: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}."
        )

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.verify()  # Checks for truncation / corruption
        # Re-open after verify() (PIL closes the stream internally)
        image = Image.open(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, Exception) as exc:
        raise InvalidImageError(f"Cannot decode image: {exc}") from exc

    try:
        image = image.convert("RGB")
    except Exception as exc:
        raise InvalidImageError(f"Cannot convert image to RGB: {exc}") from exc

    return image


# ── Normalisation helper ───────────────────────────────────────────────────────

def normalize_uncertainty(entropy: float, num_classes: int) -> float:
    """
    Normalise raw entropy to [0, 1] by dividing by the maximum possible
    entropy log(num_classes).  This makes the uncertainty score class-count
    agnostic and easier to threshold consistently.

    Args:
        entropy: Raw entropy in nats.
        num_classes: Total number of output classes.

    Returns:
        Normalised uncertainty in [0, 1].
    """
    max_entropy = float(np.log(num_classes))
    if max_entropy == 0:
        return 0.0
    return min(entropy / max_entropy, 1.0)
