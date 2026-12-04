"""End-to-end integration tests for the full ML pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from demand_ml.data import make_synthetic_demand
from demand_ml.features import FEATURE_COLUMNS, add_calendar_features, compute_feature_bounds
from demand_ml.model import train_model
from demand_ml.persistence import (
    load_feature_bounds,
    load_model,
    predict,
    save_feature_bounds,
    save_model,
)
from demand_ml.serving import app


def test_train_and_predict_integration() -> None:
    """Test full pipeline: train model, save, load, and predict."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Train model
        df = make_synthetic_demand(n_rows=200)
        model, metrics = train_model(df, test_size=0.2)
        assert metrics["mae_holdout"] > 0
        assert metrics["rmse_holdout"] > 0

        # Save model and bounds
        model_path = Path(tmpdir) / "model.joblib"
        save_model(model, model_path)
        assert model_path.exists()

        featured = add_calendar_features(df)
        bounds = compute_feature_bounds(featured[FEATURE_COLUMNS])
        bounds_path = Path(tmpdir) / "bounds.json"
        save_feature_bounds(bounds, bounds_path)
        assert bounds_path.exists()

        # Load model and bounds
        loaded_model = load_model(model_path)
        loaded_bounds = load_feature_bounds(bounds_path)
        assert loaded_bounds == bounds

        # Make predictions
        test_df = make_synthetic_demand(n_rows=10)
        featured_test = add_calendar_features(test_df)
        preds = predict(loaded_model, featured_test, use_feature_subset=True)
        assert len(preds) == 10
        assert all(p >= 0 for p in preds)


def test_api_health_endpoint() -> None:
    """Test API health endpoint."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["message"] == "demand-ml service is running"


def test_api_predict_validation() -> None:
    """Test API prediction validation."""
    with TestClient(app) as client:
        # Test valid prediction (all features in reasonable bounds)
        response = client.post(
            "/predict",
            json={"features": [15.5, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0]},
        )
        # May fail if model not loaded, but validation should pass (422 or 200)
        assert response.status_code in (200, 503)

        # Test invalid feature count
        response = client.post(
            "/predict",
            json={"features": [15.5, 60.0]},  # Only 2 features, need 7
        )
        assert response.status_code == 422

        # Test out-of-bounds feature
        response = client.post(
            "/predict",
            json={"features": [100.0, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0]},  # temp 100 is out of bounds
        )
        assert response.status_code == 422


def test_api_batch_predict_validation() -> None:
    """Test API batch prediction validation."""
    with TestClient(app) as client:
        # Test empty batch
        response = client.post(
            "/predict-batch",
            json={"features_list": []},
        )
        assert response.status_code == 422

        # Test batch exceeds max size
        response = client.post(
            "/predict-batch",
            json={"features_list": [[15.5, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0] for _ in range(1001)]},
        )
        assert response.status_code == 422

        # Test valid batch
        response = client.post(
            "/predict-batch",
            json={
                "features_list": [
                    [15.5, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0],
                    [12.0, 50.0, 15.0, 14.0, 5.0, 6.0, 0.0],
                ]
            },
        )
        # May fail if model not loaded, but validation should pass (422 or 200)
        assert response.status_code in (200, 503)


def test_drift_detection_validation() -> None:
    """Test drift detection endpoint validation."""
    with TestClient(app) as client:
        # Test valid drift check request
        response = client.post(
            "/drift-check",
            json={
                "reference_features": [
                    [15.5, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0],
                    [15.0, 61.0, 10.5, 9.0, 3.0, 8.0, 1.0],
                ],
                "current_features": [
                    [15.4, 60.5, 10.1, 9.0, 3.0, 8.0, 1.0],
                    [15.1, 60.8, 10.3, 9.0, 3.0, 8.0, 1.0],
                ],
                "psi_threshold": 0.1,
            },
        )
        # May fail if model not loaded, but validation should pass (422 or 200)
        assert response.status_code in (200, 503)

        # Test empty reference features
        response = client.post(
            "/drift-check",
            json={
                "reference_features": [],
                "current_features": [[15.5, 60.0, 10.0, 9.0, 3.0, 8.0, 1.0]],
                "psi_threshold": 0.1,
            },
        )
        assert response.status_code == 422


def test_model_prediction_quality() -> None:
    """Test model produces reasonable predictions."""
    df = make_synthetic_demand(n_rows=300, seed=42)
    model, metrics = train_model(df, test_size=0.2, random_state=42)

    # Check that model produces predictions in a reasonable range
    test_df = make_synthetic_demand(n_rows=20, seed=99)
    featured_test = add_calendar_features(test_df)
    preds = predict(model, featured_test, use_feature_subset=True)

    assert len(preds) == 20
    assert all(p >= 0 for p in preds)
    assert all(p < 500 for p in preds)  # Demand should be reasonable
    assert preds.mean() > 10  # Average demand should be non-trivial


def test_model_cross_validation() -> None:
    """Test model cross-validation produces consistent results."""
    df = make_synthetic_demand(n_rows=400, seed=42)
    model, metrics = train_model(df, test_size=0.2, random_state=42)

    # Cross-validation metrics should exist and be reasonable
    assert metrics["mae_cv_mean"] > 0
    assert metrics["mae_cv_std"] >= 0
    assert metrics["rmse_cv_mean"] > 0
    assert metrics["rmse_cv_std"] >= 0

    # Cross-validation std should be small relative to mean (consistent model)
    assert metrics["mae_cv_std"] <= metrics["mae_cv_mean"]
    assert metrics["rmse_cv_std"] <= metrics["rmse_cv_mean"]
