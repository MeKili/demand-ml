# ADR 0001: Use HistGradientBoostingRegressor for Baseline Model

**Date**: 2026-12-18  
**Status**: Accepted  
**Context**: Initial model selection for bike-share demand forecasting.

## Decision

Use scikit-learn's `HistGradientBoostingRegressor` as the baseline model for demand forecasting rather than simpler linear models or other tree-based approaches.

## Rationale

- **Speed**: Histogram-based gradient boosting is significantly faster than traditional GBDT for large datasets
- **Robustness**: Automatically handles categorical features without preprocessing; built-in regularization prevents overfitting
- **Performance**: Achieves strong MAE/RMSE on bike-share data (reference: ~40 MAE on UCI dataset)
- **Hyperparameter tuning**: Limited but meaningful search space (learning_rate, max_depth, l2_regularization)
- **Production ready**: Scikit-learn's implementation is stable, well-tested, and tightly integrated with joblib

## Alternatives Considered

- **Linear/Ridge regression**: Too simple for non-linear demand patterns; insufficient feature interactions
- **Random Forest**: Slower training, no regularization benefit for this dataset size
- **XGBoost/LightGBM**: Overkill for MVP; adds external dependencies; harder to containerize in production
- **Neural Networks**: Harder to explain predictions; requires more tuning; overkill for tabular time-series data at this scale

## Consequences

- **Positive**: Fast training, good generalization, easy to interpret feature importance
- **Negative**: Limited ensemble flexibility; feature interactions must be engineered explicitly (future work)
