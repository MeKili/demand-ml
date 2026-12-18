# ADR 0002: Use FastAPI + Pydantic for Model Serving

**Date**: 2026-12-18  
**Status**: Accepted  
**Context**: Choosing HTTP framework and request validation for model serving API.

## Decision

Use FastAPI with Pydantic for the serving layer, providing REST endpoints with automatic input validation, Prometheus metrics, and async support.

## Rationale

- **Async ready**: Built on ASIO; supports async endpoints for future I/O-bound operations (batch processing, external API calls)
- **Validation**: Pydantic field validators provide declarative request/response schemas with automatic OpenAPI documentation
- **Type safety**: Tight integration with mypy --strict mode; catches errors at development time
- **Performance**: Uvicorn + Starlette is fast; request middleware for metrics tracking is lightweight
- **Developer experience**: Auto-generated Swagger UI (/docs) aids debugging; error responses are consistent
- **Production patterns**: Lifespan context managers (startup/shutdown) handle model loading cleanly; middleware for request tracking

## Alternatives Considered

- **Flask**: Minimal; requires manual validation and OpenAPI; slower; less async support
- **Django REST Framework**: Heavyweight; overkill for a single-model serving app; slower startup
- **gRPC**: Better for microservices; overkill for external API; adds complexity for client integration
- **Custom ASGI**: Too low-level; reinvents validation and documentation

## Consequences

- **Positive**: Clean request/response contracts, auto-docs, easy to add monitoring/metrics middleware, mypy-friendly
- **Negative**: Starlette has httpx deprecation warning (httpx2 not yet stable); small ecosystem compared to Django
