# Architecture Decision Records (ADRs)

This directory documents key architectural decisions made during the development of `demand-ml`.

## Overview

An Architecture Decision Record (ADR) is a lightweight document that captures an important architectural decision made in a project, including:
- **Context**: The issue or requirement that motivated the decision
- **Decision**: What was chosen and how
- **Rationale**: Why this decision was made
- **Alternatives**: Other options considered and why they were rejected
- **Consequences**: Positive and negative effects of the decision

ADRs help future developers understand the project's design philosophy and design constraints, reducing the need for reverse-engineering decisions.

## Index

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-use-histgradientboosting-for-baseline.md) | Use HistGradientBoostingRegressor for Baseline | Accepted |
| [0002](0002-fastapi-pydantic-serving-layer.md) | Use FastAPI + Pydantic for Model Serving | Accepted |
| [0003](0003-mlflow-for-experiment-tracking.md) | Use MLflow for Experiment Tracking | Accepted |
| [0004](0004-feature-bounds-validation.md) | Hardcoded + Trainable Feature Bounds | Accepted |

## Contributing New ADRs

When proposing a new architectural decision:

1. Create a new file: `docs/adr/000N-short-title.md` (increment the number)
2. Use the template below
3. Keep it concise (typically 1-2 pages)
4. Submit as a pull request for discussion and approval
5. Update this README with the new ADR index entry

### ADR Template

```markdown
# ADR 000N: Short Title

**Date**: YYYY-MM-DD  
**Status**: Proposed | Accepted | Deprecated | Superseded  
**Context**: One paragraph describing the issue or requirement.

## Decision

One paragraph stating what was decided and how.

## Rationale

One to three paragraphs explaining why this decision was made over alternatives.

## Alternatives Considered

- **Alternative 1**: Why rejected
- **Alternative 2**: Why rejected

## Consequences

**Positive**:
- Benefit 1
- Benefit 2

**Negative**:
- Drawback 1
- Drawback 2

## Future Work (optional)

List planned improvements or evolution of this decision.
```

## References

- [Lightweight Architecture Decision Records](https://adr.github.io/)
- [ADR GitHub Organization](https://github.com/adr)
- [When Should I Write an ADR?](https://adr.github.io/adr-guidelines/)
