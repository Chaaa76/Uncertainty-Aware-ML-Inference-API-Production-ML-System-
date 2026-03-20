"""
Pydantic schemas for request/response validation.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class PredictionResponse(BaseModel):
    """Single image prediction response."""

    prediction: str = Field(..., description="Predicted class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Mean softmax confidence score")
    uncertainty: float = Field(..., ge=0.0, description="Predictive uncertainty (entropy over MC samples)")
    risk_level: RiskLevel = Field(..., description="Risk level based on uncertainty thresholds")

    model_config = {
        "json_schema_extra": {
            "example": {
                "prediction": "golden retriever",
                "confidence": 0.87,
                "uncertainty": 0.043,
                "risk_level": "LOW",
            }
        }
    }


class BatchPredictionItem(BaseModel):
    """Single item within a batch prediction response."""

    filename: str = Field(..., description="Original filename of the uploaded image")
    prediction: str = Field(..., description="Predicted class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Mean softmax confidence score")
    uncertainty: float = Field(..., ge=0.0, description="Predictive uncertainty")
    risk_level: RiskLevel = Field(..., description="Risk level based on uncertainty thresholds")
    error: Optional[str] = Field(None, description="Error message if prediction failed for this item")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    results: List[BatchPredictionItem] = Field(..., description="List of prediction results")
    total: int = Field(..., description="Total number of images submitted")
    successful: int = Field(..., description="Number of successfully processed images")
    failed: int = Field(..., description="Number of failed predictions")

    model_config = {
        "json_schema_extra": {
            "example": {
                "results": [
                    {
                        "filename": "cat.jpg",
                        "prediction": "tabby cat",
                        "confidence": 0.91,
                        "uncertainty": 0.032,
                        "risk_level": "LOW",
                        "error": None,
                    }
                ],
                "total": 1,
                "successful": 1,
                "failed": 0,
            }
        }
    }


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether the model is loaded and ready")
    mc_samples: int = Field(..., description="Number of Monte Carlo forward passes per prediction")
    device: str = Field(..., description="Compute device in use (cpu/cuda)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "mc_samples": 20,
                "device": "cpu",
            }
        }
    }


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Error classification")

    model_config = {
        "json_schema_extra": {
            "example": {
                "detail": "Uploaded file is not a valid image.",
                "error_type": "InvalidImageError",
            }
        }
    }
