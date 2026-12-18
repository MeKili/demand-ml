# ADR 0004: Hardcoded + Trainable Feature Bounds for Input Validation

**Date**: 2026-12-18  
**Status**: Accepted  
**Context**: Validating incoming feature values in /predict and /predict-batch endpoints.

## Decision

Use a two-layer bounds validation system:
1. **Hardcoded defaults**: Fallback bounds based on domain knowledge (e.g., temp: -10 to 50°C, humidity: 0 to 100%)
2. **Trainable bounds**: Compute min/max feature ranges during training, persisted to feature_bounds.json

Endpoints load trainable bounds at startup if available; fall back to hardcoded defaults if training hasn't run.

## Rationale

- **Domain safety**: Hardcoded bounds catch out-of-range requests before model inference; prevents silent bad predictions
- **Data-driven**: Trainable bounds adapt to actual training data distribution; catches train/serve drift early
- **Pydantic integration**: Field validators reject invalid requests at the HTTP layer before reaching model code
- **Production ready**: Bounds file (JSON) is lightweight; loaded at startup, cached in memory; zero runtime overhead
- **Debuggable**: Clear error messages indicate which feature(s) violated bounds; aids troubleshooting

## Alternatives Considered

- **No validation**: Dangerous; model could produce nonsensical predictions for out-of-range inputs
- **Model-based validation**: SHAP explainability or statistical tests; too slow for per-request validation
- **Dynamic validation**: Query bounds from MLflow at prediction time; adds latency and network calls
- **Lenient validation**: Allow small violations; risks propagating bad data; makes debugging harder

## Consequences

- **Positive**: Catches data quality issues early, fail-fast approach, clear error messages, minimal overhead
- **Negative**: Hardcoded defaults require manual maintenance; feature_bounds.json could drift from training data if training data changes

## Future Work

- Automate bounds discovery from training data statistics (quantiles, z-score outlier detection)
- Add configurable strictness levels (allow 1%, 5%, 10% violations)
- Log rejected requests for drift detection
