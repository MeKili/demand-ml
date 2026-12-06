"""Train the baseline model on real UCI Bike Sharing data and report holdout metrics."""

from __future__ import annotations

import logging

from demand_ml.config import get_settings
from demand_ml.data import load_uci_bike_sharing
from demand_ml.features import FEATURE_COLUMNS, add_calendar_features, compute_feature_bounds
from demand_ml.model import compute_feature_importance, train_model
from demand_ml.persistence import save_feature_bounds, save_model
from demand_ml.tracking import log_training_run

logger = logging.getLogger(__name__)


def main() -> None:
    """Train baseline model on UCI data, save to models/, and log to MLflow.

    Also computes and saves feature bounds for serving layer validation.
    """
    settings = get_settings()
    df = load_uci_bike_sharing(settings.data_dir)
    model, metrics = train_model(
        df, test_size=settings.test_size, random_state=settings.random_state
    )
    logger.info(f"Holdout: MAE={metrics['mae_holdout']:.2f} RMSE={metrics['rmse_holdout']:.2f}")
    logger.info(
        f"CV: MAE={metrics['mae_cv_mean']:.2f}±{metrics['mae_cv_std']:.2f} "
        f"RMSE={metrics['rmse_cv_mean']:.2f}±{metrics['rmse_cv_std']:.2f}"
    )

    model_path = f"{settings.model_dir}/baseline.joblib"
    save_model(model, model_path)
    logger.info(f"Model saved to {model_path}")

    featured = add_calendar_features(df)
    bounds = compute_feature_bounds(featured[FEATURE_COLUMNS])
    bounds_path = f"{settings.model_dir}/feature_bounds.json"
    save_feature_bounds(bounds, bounds_path)
    logger.info(f"Feature bounds saved to {bounds_path}")

    feature_importance = compute_feature_importance(model, FEATURE_COLUMNS)
    run_id = log_training_run(
        model,
        metrics,
        experiment_name="demand-forecasting",
        run_name="baseline",
        feature_importance=feature_importance,
    )
    logger.info(f"MLflow run ID: {run_id}")


if __name__ == "__main__":
    main()
