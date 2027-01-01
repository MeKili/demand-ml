"""FastAPI application for model serving and health checks."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import generate_latest
from pydantic import BaseModel, ConfigDict, field_validator

from demand_ml.config import get_settings
from demand_ml.features import FEATURE_COLUMNS
from demand_ml.metrics import (
    ACTIVE_MODELS,
    MODEL_DRIFT_ALERTS,
    PREDICTION_ERRORS,
    PREDICTION_VALUES,
    REQUEST_COUNT,
    REQUEST_LATENCY,
)
from demand_ml.model import compute_feature_importance, compute_shap_values
from demand_ml.monitoring import detect_feature_drift
from demand_ml.persistence import load_feature_bounds, load_model, load_model_metadata, predict

logger = logging.getLogger(__name__)

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "temp": (-10.0, 50.0),
    "humidity": (0.0, 100.0),
    "windspeed": (0.0, 100.0),
    "hour": (0.0, 23.0),
    "dayofweek": (0.0, 6.0),
    "month": (1.0, 12.0),
    "is_weekend": (0.0, 1.0),
}
"""Feature bounds for input validation; loaded from file at startup if available."""


def _validate_features_batch(
    features_list: list[list[float]], allow_empty: bool = False, max_batch_size: int | None = None
) -> None:
    """Validate a batch of feature samples; raises ValueError on validation failure."""
    if not features_list and not allow_empty:
        raise ValueError("features_list cannot be empty")
    if max_batch_size and len(features_list) > max_batch_size:
        raise ValueError(f"Batch size {len(features_list)} exceeds max {max_batch_size}")
    for features in features_list:
        if len(features) != len(FEATURE_COLUMNS):
            raise ValueError(f"Expected {len(FEATURE_COLUMNS)} features, got {len(features)}")
        for col, value in zip(FEATURE_COLUMNS, features, strict=True):
            if math.isnan(value):
                raise ValueError(f"Feature '{col}' contains NaN value")
            if math.isinf(value):
                raise ValueError(f"Feature '{col}' contains infinity value")
            min_val, max_val = FEATURE_BOUNDS[col]
            if not (min_val <= value <= max_val):
                raise ValueError(
                    f"Feature '{col}' value {value} outside bounds [{min_val}, {max_val}]"
                )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan: load model, bounds, and metadata on startup, cleanup on shutdown.

    Sets app.state.model, app.state.model_metadata and updates Prometheus ACTIVE_MODELS gauge.
    """
    settings = get_settings()
    model_path = Path(settings.model_dir) / settings.model_filename
    if model_path.exists():
        app.state.model = load_model(model_path)
        logger.info(f"Model loaded from {model_path}")
        ACTIVE_MODELS.set(1)
    else:
        app.state.model = None
        logger.warning(f"Model not found at {model_path}")
        ACTIVE_MODELS.set(0)

    bounds_path = Path(settings.model_dir) / "feature_bounds.json"
    if bounds_path.exists():
        try:
            FEATURE_BOUNDS.clear()
            FEATURE_BOUNDS.update(load_feature_bounds(bounds_path))
            logger.info(f"Feature bounds loaded from {bounds_path}")
        except Exception as e:
            logger.warning(f"Failed to load feature bounds from {bounds_path}: {e}")
            logger.info("Using default feature bounds")
    else:
        logger.debug(f"Feature bounds file not found at {bounds_path}; using defaults")

    metadata_path = Path(settings.model_dir) / "model_metadata.json"
    if metadata_path.exists():
        try:
            app.state.model_metadata = load_model_metadata(metadata_path)
            logger.info(f"Model metadata loaded from {metadata_path}")
        except Exception as e:
            logger.warning(f"Failed to load model metadata from {metadata_path}: {e}")
            app.state.model_metadata = {}
    else:
        logger.debug(f"Model metadata file not found at {metadata_path}")
        app.state.model_metadata = {}

    yield
    logger.info("Shutting down demand-ml service")
    ACTIVE_MODELS.set(0)


app = FastAPI(title="demand-ml", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def track_metrics(request: Request, call_next):  # type: ignore
    """Track HTTP request count and latency by endpoint using Prometheus metrics."""
    path = request.url.path
    if path.startswith("/metrics") or path.startswith("/docs") or path.startswith("/openapi"):
        return await call_next(request)

    endpoint = path.split("/")[1] or "root"
    REQUEST_COUNT.labels(endpoint=endpoint).inc()
    start_time = time.time()
    response = await call_next(request)
    latency = time.time() - start_time
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)
    return response


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    message: str


class PredictRequest(BaseModel):
    """Single prediction request with feature bounds validation."""

    model_config = ConfigDict(
        json_schema_extra={"example": {"features": [15.5, 60, 10, 9, 3, 8, 1]}}
    )

    features: list[float]

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: list[float]) -> list[float]:
        """Validate feature count matches FEATURE_COLUMNS and each value is within bounds."""
        _validate_features_batch([v])
        return v


class PredictResponse(BaseModel):
    """Forecasted demand."""

    predicted_demand: float


class BatchPredictRequest(BaseModel):
    """Batch prediction request with feature bounds validation."""

    features_list: list[list[float]]

    @field_validator("features_list")
    @classmethod
    def validate_features_list(cls, v: list[list[float]]) -> list[list[float]]:
        """Validate all samples have correct feature count and values within bounds.

        Rejects empty list and batches > 1000 samples.
        """
        _validate_features_batch(v, max_batch_size=1000)
        return v


class BatchPredictResponse(BaseModel):
    """Multiple forecasts."""

    predictions: list[float]


class DriftCheckRequest(BaseModel):
    """Feature drift check request with feature bounds validation."""

    reference_features: list[list[float]]
    current_features: list[list[float]]
    psi_threshold: float = 0.1

    @field_validator("reference_features")
    @classmethod
    def validate_reference_features(cls, v: list[list[float]]) -> list[list[float]]:
        """Validate reference features have correct count and values within bounds."""
        _validate_features_batch(v)
        return v

    @field_validator("current_features")
    @classmethod
    def validate_current_features(cls, v: list[list[float]]) -> list[list[float]]:
        """Validate current features have correct count and values within bounds."""
        _validate_features_batch(v)
        return v


class DriftCheckResponse(BaseModel):
    """Drift detection result."""

    has_drift: bool
    psi_by_feature: dict[str, float]


class FeatureImportanceResponse(BaseModel):
    """Feature importance scores from trained model."""

    importance_by_feature: dict[str, float]


class ExplainRequest(BaseModel):
    """SHAP explanation request for single sample."""

    features: list[float]

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: list[float]) -> list[float]:
        """Validate feature count matches FEATURE_COLUMNS and each value is within bounds."""
        _validate_features_batch([v])
        return v


class ExplainResponse(BaseModel):
    """SHAP contribution scores for each feature."""

    shap_contributions: dict[str, float]
    base_value: float | None = None


class ModelInfoResponse(BaseModel):
    """Model metadata and performance information."""

    trained_at: str | None = None
    training_samples: int | None = None
    features: list[str] | None = None
    model_type: str | None = None
    metrics: dict[str, float] | None = None
    feature_importance: dict[str, float] | None = None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint; always returns ok if service is running."""
    logger.debug("Health check requested")
    return HealthResponse(status="ok", message="demand-ml service is running")


@app.post("/predict", response_model=PredictResponse)
def predict_demand(request: PredictRequest, req: Request) -> PredictResponse:
    """Generate single demand forecast from validated features; returns 503 if model not loaded."""
    model = getattr(req.app.state, "model", None)
    if model is None:
        logger.error("Prediction requested but model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded at startup")
    try:
        features_df = pd.DataFrame([request.features], columns=FEATURE_COLUMNS)
        pred = predict(model, features_df, use_feature_subset=False)
        result = float(pred.iloc[0])
        PREDICTION_VALUES.observe(result)
        logger.info(f"Prediction completed: demand={result:.2f}")
        return PredictResponse(predicted_demand=result)
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        PREDICTION_ERRORS.labels(error_type="model_load_error").inc()
        raise HTTPException(status_code=503, detail=f"Model not found: {e}") from e
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        PREDICTION_ERRORS.labels(error_type="model_error").inc()
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}") from e


@app.post("/predict-batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest, req: Request) -> BatchPredictResponse:
    """Generate batch forecasts for up to 1000 samples; validates all features."""
    model = getattr(req.app.state, "model", None)
    if model is None:
        logger.error("Batch prediction requested but model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded at startup")
    try:
        features_df = pd.DataFrame(request.features_list, columns=FEATURE_COLUMNS)
        preds = predict(model, features_df, use_feature_subset=False)
        for pred_val in preds:
            PREDICTION_VALUES.observe(float(pred_val))
        logger.info(f"Batch prediction completed: {len(preds)} samples")
        return BatchPredictResponse(predictions=preds.tolist())
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        PREDICTION_ERRORS.labels(error_type="model_load_error").inc()
        raise HTTPException(status_code=503, detail=f"Model not found: {e}") from e
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        PREDICTION_ERRORS.labels(error_type="model_error").inc()
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {e}") from e


@app.get("/feature-importance", response_model=FeatureImportanceResponse)
def feature_importance(req: Request) -> FeatureImportanceResponse:
    """Retrieve feature importance scores from loaded model; returns 503 if model not loaded."""
    model = getattr(req.app.state, "model", None)
    if model is None:
        logger.error("Feature importance requested but model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded at startup")
    try:
        importance = compute_feature_importance(model, FEATURE_COLUMNS)
        logger.info(f"Feature importance retrieved: {len(importance)} features")
        return FeatureImportanceResponse(importance_by_feature=importance)
    except Exception as e:
        logger.error(f"Feature importance retrieval failed: {e}")
        raise HTTPException(status_code=400, detail=f"Feature importance failed: {e}") from e


@app.post("/explain", response_model=ExplainResponse)
def explain_prediction(request: ExplainRequest, req: Request) -> ExplainResponse:
    """Generate SHAP-based explanation for single prediction.

    Returns feature contributions that explain deviation from base value.
    Returns 503 if model not loaded.
    """
    model = getattr(req.app.state, "model", None)
    if model is None:
        logger.error("Explanation requested but model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded at startup")
    try:
        features_df = pd.DataFrame([request.features], columns=FEATURE_COLUMNS)
        shap_dict = compute_shap_values(model, features_df, FEATURE_COLUMNS)
        if not shap_dict:
            raise ValueError("Failed to compute SHAP values for model")
        contributions = shap_dict.get("0", {})
        logger.info(f"SHAP explanation generated: {len(contributions)} features")
        return ExplainResponse(shap_contributions=contributions)
    except Exception as e:
        logger.error(f"Explanation generation failed: {e}")
        raise HTTPException(status_code=400, detail=f"Explanation failed: {e}") from e


@app.post("/drift-check", response_model=DriftCheckResponse)
def check_drift(request: DriftCheckRequest) -> DriftCheckResponse:
    """Detect feature drift between reference and current samples using PSI.

    Returns has_drift boolean and PSI score per feature.
    """
    try:
        reference_df = pd.DataFrame(request.reference_features, columns=FEATURE_COLUMNS)
        current_df = pd.DataFrame(request.current_features, columns=FEATURE_COLUMNS)
        drift_result = detect_feature_drift(
            reference_df, current_df, psi_threshold=request.psi_threshold
        )
        if drift_result["has_drift"]:
            logger.warning(f"Feature drift detected: {drift_result['psi_by_feature']}")
            MODEL_DRIFT_ALERTS.labels(severity="warning").inc()
        else:
            logger.info("Drift check completed: no drift detected")
        return DriftCheckResponse(
            has_drift=drift_result["has_drift"],
            psi_by_feature=drift_result["psi_by_feature"],
        )
    except Exception as e:
        logger.error(f"Drift check failed: {e}")
        raise HTTPException(status_code=400, detail=f"Drift check failed: {e}") from e


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(req: Request) -> ModelInfoResponse:
    """Return model metadata including training date, features, and performance metrics."""
    metadata = getattr(req.app.state, "model_metadata", {})
    if not metadata:
        logger.debug("No model metadata available")
        return ModelInfoResponse()
    return ModelInfoResponse(
        trained_at=metadata.get("trained_at"),
        training_samples=metadata.get("training_samples"),
        features=metadata.get("features"),
        model_type=metadata.get("model_type"),
        metrics=metadata.get("metrics"),
        feature_importance=metadata.get("feature_importance"),
    )


@app.get("/metrics")
def metrics() -> str:
    """Expose Prometheus metrics in text format."""
    return generate_latest().decode("utf-8")
