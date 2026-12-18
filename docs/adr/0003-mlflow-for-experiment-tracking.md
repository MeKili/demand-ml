# ADR 0003: Use MLflow for Experiment Tracking and Model Registry

**Date**: 2026-12-18  
**Status**: Accepted  
**Context**: Tracking training metrics, hyperparameter combinations, and model artifacts.

## Decision

Use MLflow as the experiment tracking and model registry backend for training, hyperparameter search, and model versioning.

## Rationale

- **Separation of concerns**: Decouples training logic from metric logging; makes experiments reproducible
- **Hyperparameter tracking**: Automatic logging of parameters, metrics, and feature importance; easy search/compare
- **Model artifacts**: Joblib models stored with training metadata; reproducible inference with captured environment
- **Dashboard**: Built-in UI (mlruns/) for visualizing experiments; searchable by metrics, parameters
- **Integration**: Works seamlessly with scikit-learn; minimal setup needed
- **Production path**: File-based backend suitable for MVP; straightforward migration to PostgreSQL backend for concurrent production access

## Alternatives Considered

- **Wandb**: Excellent but cloud-based; external dependency; overkill for internal MVP
- **Neptune**: Similar to Wandb; adds network calls during training
- **Custom logging**: Too manual; loses comparison/search capabilities
- **TensorBoard**: Designed for deep learning; overkill for scikit-learn
- **DVC**: Primarily version control for data; not focused on experiment tracking

## Consequences

- **Positive**: Reproducible experiments, easy hyperparameter comparison, clean metric logging, path to production registry
- **Negative**: File-based backend not suitable for concurrent production access; migration to PostgreSQL required for scaling

## Future Work

- Migrate to PostgreSQL backend when production deployment supports concurrent model updates
- Add remote artifact store (S3, Azure Blob) for distributed training scenarios
