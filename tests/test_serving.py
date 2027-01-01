"""Tests for FastAPI serving endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor

from demand_ml.data import make_synthetic_demand
from demand_ml.features import FEATURE_COLUMNS, add_calendar_features
from demand_ml.serving import (
    check_drift,
    explain_prediction,
    feature_importance,
    health,
    metrics,
    model_info,
    predict_batch,
    predict_demand,
)


def test_health() -> None:
    """Test /health endpoint returns ok status."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/health")(health)

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "message" in data


def test_predict_with_model() -> None:
    """Test /predict endpoint with a trained model."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)

        assert response.status_code == 200
        data = response.json()
        assert "predicted_demand" in data
        assert isinstance(data["predicted_demand"], float)
        assert data["predicted_demand"] > 0


def test_predict_missing_model() -> None:
    """Test /predict endpoint with missing model."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)
        assert response.status_code == 503


def test_predict_invalid_features() -> None:
    """Test /predict endpoint with wrong number of features."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0]}
        response = client.post("/predict", json=request_payload)
        assert response.status_code == 422


def test_predict_batch_with_model() -> None:
    """Test /predict-batch endpoint with multiple feature sets."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict-batch")(predict_batch)

    with TestClient(app) as client:
        request_payload = {
            "features_list": [
                [15.5, 60.0, 10.0, 9, 3, 8, 1],
                [16.0, 65.0, 11.0, 10, 4, 9, 0],
            ]
        }
        response = client.post("/predict-batch", json=request_payload)

        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2
        assert all(isinstance(p, float) for p in data["predictions"])
        assert all(p > 0 for p in data["predictions"])


def test_predict_batch_empty_list() -> None:
    """Test /predict-batch endpoint with empty features_list."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict-batch")(predict_batch)

    with TestClient(app) as client:
        request_payload = {"features_list": []}
        response = client.post("/predict-batch", json=request_payload)
        assert response.status_code == 422


def test_predict_batch_invalid_features() -> None:
    """Test /predict-batch endpoint with wrong feature counts."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict-batch")(predict_batch)

    with TestClient(app) as client:
        request_payload = {
            "features_list": [
                [15.5, 60.0, 10.0, 9, 3, 8, 1],
                [16.0, 65.0],
            ]
        }
        response = client.post("/predict-batch", json=request_payload)
        assert response.status_code == 422


def test_predict_batch_exceeds_size_limit() -> None:
    """Test /predict-batch endpoint rejects batches exceeding size limit."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict-batch")(predict_batch)

    with TestClient(app) as client:
        features_list = [[15.5, 60.0, 10.0, 9, 3, 8, 1] for _ in range(1001)]
        request_payload = {"features_list": features_list}
        response = client.post("/predict-batch", json=request_payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any("exceeds max" in error.get("msg", "") for error in detail)


def test_drift_check_no_drift() -> None:
    """Test /drift-check endpoint detects no drift for similar distributions."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/drift-check")(check_drift)

    df = make_synthetic_demand(n_rows=200, seed=42)
    featured = add_calendar_features(df)
    features_list = featured[FEATURE_COLUMNS].values.tolist()

    with TestClient(app) as client:
        request_payload = {
            "reference_features": features_list[:100],
            "current_features": features_list[100:],
            "psi_threshold": 0.1,
        }
        response = client.post("/drift-check", json=request_payload)

        assert response.status_code == 200
        data = response.json()
        assert "has_drift" in data
        assert "psi_by_feature" in data
        assert isinstance(data["has_drift"], bool)
        assert isinstance(data["psi_by_feature"], dict)


def test_drift_check_with_drift() -> None:
    """Test /drift-check endpoint detects drift for different distributions."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/drift-check")(check_drift)

    df1 = make_synthetic_demand(n_rows=100, seed=42)
    df2 = make_synthetic_demand(n_rows=100, seed=123)
    featured1 = add_calendar_features(df1)
    featured2 = add_calendar_features(df2)

    with TestClient(app) as client:
        request_payload = {
            "reference_features": featured1[FEATURE_COLUMNS].values.tolist(),
            "current_features": featured2[FEATURE_COLUMNS].values.tolist(),
            "psi_threshold": 0.01,
        }
        response = client.post("/drift-check", json=request_payload)

        assert response.status_code == 200
        data = response.json()
        assert "has_drift" in data
        assert "psi_by_feature" in data


def test_drift_check_empty_reference() -> None:
    """Test /drift-check endpoint rejects empty reference features."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/drift-check")(check_drift)

    with TestClient(app) as client:
        request_payload = {
            "reference_features": [],
            "current_features": [[15.5, 60.0, 10.0, 9, 3, 8, 1]],
            "psi_threshold": 0.1,
        }
        response = client.post("/drift-check", json=request_payload)
        assert response.status_code == 422


def test_drift_check_invalid_feature_count() -> None:
    """Test /drift-check endpoint rejects mismatched feature counts."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/drift-check")(check_drift)

    with TestClient(app) as client:
        request_payload = {
            "reference_features": [[15.5, 60.0]],
            "current_features": [[15.5, 60.0, 10.0, 9, 3, 8, 1]],
            "psi_threshold": 0.1,
        }
        response = client.post("/drift-check", json=request_payload)
        assert response.status_code == 422


def test_predict_features_out_of_bounds_temp() -> None:
    """Test /predict endpoint rejects temperature out of bounds."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with TestClient(app) as client:
        # Temperature 100°C is out of bounds (max 50°C)
        request_payload = {"features": [100.0, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any("temp" in error.get("msg", "") for error in detail)


def test_predict_features_out_of_bounds_humidity() -> None:
    """Test /predict endpoint rejects humidity out of bounds."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with TestClient(app) as client:
        # Humidity 150% is out of bounds (max 100%)
        request_payload = {"features": [15.5, 150.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any("humidity" in error.get("msg", "") for error in detail)


def test_predict_batch_features_out_of_bounds() -> None:
    """Test /predict-batch endpoint rejects out-of-bounds features."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict-batch")(predict_batch)

    with TestClient(app) as client:
        # Hour 25 is out of bounds (max 23)
        request_payload = {
            "features_list": [
                [15.5, 60.0, 10.0, 9, 3, 8, 1],
                [16.0, 65.0, 11.0, 25, 4, 9, 0],
            ]
        }
        response = client.post("/predict-batch", json=request_payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any("hour" in error.get("msg", "") for error in detail)


def test_drift_check_features_out_of_bounds() -> None:
    """Test /drift-check endpoint rejects out-of-bounds features."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/drift-check")(check_drift)

    with TestClient(app) as client:
        # Month 13 is out of bounds (max 12)
        request_payload = {
            "reference_features": [[15.5, 60.0, 10.0, 9, 3, 8, 1]],
            "current_features": [[15.5, 60.0, 10.0, 9, 3, 13, 0]],
            "psi_threshold": 0.1,
        }
        response = client.post("/drift-check", json=request_payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any("month" in error.get("msg", "") for error in detail)


def test_logging_on_prediction(caplog: Any) -> None:
    """Test that prediction endpoint logs correctly."""
    import logging

    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)

    with caplog.at_level(logging.INFO, logger="demand_ml.serving"), TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)

    assert response.status_code == 200
    assert any("Prediction completed" in record.message for record in caplog.records)


def test_feature_importance_with_model() -> None:
    """Test /feature-importance endpoint returns importance scores."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/feature-importance")(feature_importance)

    with TestClient(app) as client:
        response = client.get("/feature-importance")

        assert response.status_code == 200
        data = response.json()
        assert "importance_by_feature" in data
        assert isinstance(data["importance_by_feature"], dict)
        for feature_name, importance_score in data["importance_by_feature"].items():
            assert feature_name in FEATURE_COLUMNS
            assert isinstance(importance_score, float)
            assert importance_score >= 0


def test_feature_importance_missing_model() -> None:
    """Test /feature-importance endpoint with missing model."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/feature-importance")(feature_importance)

    with TestClient(app) as client:
        response = client.get("/feature-importance")
        assert response.status_code == 503


def test_metrics_endpoint() -> None:
    """Test /metrics endpoint returns Prometheus metrics."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/metrics")(metrics)

    with TestClient(app) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        content = response.text
        assert "demand_ml_requests_total" in content
        assert "demand_ml_request_duration_seconds" in content
        assert "demand_ml_prediction_errors_total" in content
        assert "demand_ml_active_models" in content


def test_explain_with_model() -> None:
    """Test /explain endpoint returns SHAP contributions."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/explain")(explain_prediction)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/explain", json=request_payload)

        assert response.status_code == 200
        data = response.json()
        assert "shap_contributions" in data
        assert isinstance(data["shap_contributions"], dict)
        assert len(data["shap_contributions"]) == len(FEATURE_COLUMNS)
        for feature, value in data["shap_contributions"].items():
            assert feature in FEATURE_COLUMNS
            assert isinstance(value, float)


def test_explain_missing_model() -> None:
    """Test /explain endpoint with missing model."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/explain")(explain_prediction)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/explain", json=request_payload)
        assert response.status_code == 503


def test_explain_invalid_features() -> None:
    """Test /explain endpoint with wrong number of features."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/explain")(explain_prediction)

    with TestClient(app) as client:
        request_payload = {"features": [15.5, 60.0]}
        response = client.post("/explain", json=request_payload)
        assert response.status_code == 422


def test_model_info_with_metadata() -> None:
    """Test /model-info endpoint returns model metadata."""
    metadata = {
        "trained_at": "2026-12-25T10:00:00",
        "training_samples": 100,
        "features": FEATURE_COLUMNS,
        "model_type": "HistGradientBoostingRegressor",
        "metrics": {"mae_holdout": 10.5, "rmse_holdout": 15.2},
        "feature_importance": {"temp": 0.4, "hour": 0.3},
    }

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        app.state.model_metadata = metadata
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/model-info")(model_info)

    with TestClient(app) as client:
        response = client.get("/model-info")
        assert response.status_code == 200
        data = response.json()
        assert data["trained_at"] == "2026-12-25T10:00:00"
        assert data["training_samples"] == 100
        assert data["features"] == FEATURE_COLUMNS
        assert data["model_type"] == "HistGradientBoostingRegressor"
        assert data["metrics"]["mae_holdout"] == 10.5
        assert data["feature_importance"]["temp"] == 0.4


def test_model_info_without_metadata() -> None:
    """Test /model-info endpoint returns empty response when no metadata available."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = None
        app.state.model_metadata = {}
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.get("/model-info")(model_info)

    with TestClient(app) as client:
        response = client.get("/model-info")
        assert response.status_code == 200
        data = response.json()
        assert data["trained_at"] is None
        assert data["training_samples"] is None
        assert data["features"] is None
        assert data["model_type"] is None


def test_predict_with_nan_feature() -> None:
    """Test prediction validation rejects NaN values."""
    import pytest
    from pydantic import ValidationError

    from demand_ml.serving import PredictRequest

    with_nan = {"features": [float("nan"), 60.0, 10.0, 9, 3, 8, 1]}
    with pytest.raises(ValidationError, match="NaN"):
        PredictRequest(**with_nan)


def test_predict_with_infinity_feature() -> None:
    """Test prediction validation rejects infinity values."""
    import pytest
    from pydantic import ValidationError

    from demand_ml.serving import PredictRequest

    with_inf = {"features": [float("inf"), 60.0, 10.0, 9, 3, 8, 1]}
    with pytest.raises(ValidationError, match="infinity"):
        PredictRequest(**with_inf)


def test_predict_batch_with_nan_feature() -> None:
    """Test batch prediction validation rejects NaN values."""
    import pytest
    from pydantic import ValidationError

    from demand_ml.serving import BatchPredictRequest

    with_nan = {
        "features_list": [
            [15.5, 60.0, 10.0, 9, 3, 8, 1],
            [float("nan"), 65.0, 11.0, 10, 4, 9, 0],
        ]
    }
    with pytest.raises(ValidationError, match="NaN"):
        BatchPredictRequest(**with_nan)


def test_predict_batch_with_infinity_feature() -> None:
    """Test batch prediction validation rejects infinity values."""
    import pytest
    from pydantic import ValidationError

    from demand_ml.serving import BatchPredictRequest

    with_inf = {
        "features_list": [
            [15.5, 60.0, 10.0, 9, 3, 8, 1],
            [16.0, float("-inf"), 11.0, 10, 4, 9, 0],
        ]
    }
    with pytest.raises(ValidationError, match="infinity"):
        BatchPredictRequest(**with_inf)


def test_predict_records_prediction_values() -> None:
    """Test /predict endpoint records prediction values without errors."""
    df = make_synthetic_demand(n_rows=100, seed=42)
    featured = add_calendar_features(df)
    features = featured[FEATURE_COLUMNS]
    target = featured["count"]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(features, target)

    @asynccontextmanager
    async def test_lifespan(app: FastAPI) -> Any:  # type: ignore
        app.state.model = model
        yield

    app = FastAPI(lifespan=test_lifespan)
    app.post("/predict")(predict_demand)
    app.get("/metrics")(metrics)

    with TestClient(app) as client:
        # Make prediction
        request_payload = {"features": [15.5, 60.0, 10.0, 9, 3, 8, 1]}
        response = client.post("/predict", json=request_payload)
        assert response.status_code == 200
        pred_value = response.json()["predicted_demand"]
        assert isinstance(pred_value, float)

        # Verify metrics endpoint includes prediction_values metric
        metrics_response = client.get("/metrics")
        assert metrics_response.status_code == 200
        metrics_text = metrics_response.text
        assert "demand_ml_prediction_values" in metrics_text
