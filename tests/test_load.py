"""Simple load test for API endpoints using concurrent requests."""

from __future__ import annotations

import concurrent.futures
import time

from fastapi.testclient import TestClient

from demand_ml.serving import app


def test_concurrent_health_checks() -> None:
    """Test /health endpoint under simulated concurrent load."""
    client = TestClient(app)

    def make_request() -> int:
        response = client.get("/health")
        return response.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_request) for _ in range(20)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert all(status == 200 for status in results), "All health checks should return 200"
    assert len(results) == 20, "All requests should complete"


def test_concurrent_predictions() -> None:
    """Test /predict endpoint under simulated concurrent load."""
    client = TestClient(app)

    def make_prediction() -> int:
        response = client.post(
            "/predict",
            json={"features": [15.5, 60, 10, 9, 3, 8, 1]},
        )
        return response.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_prediction) for _ in range(10)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert all(status in (200, 503) for status in results), (
        "All predictions should return 200 or 503"
    )
    assert len(results) == 10, "All requests should complete"


def test_concurrent_batch_predictions() -> None:
    """Test /predict-batch endpoint under simulated concurrent load."""
    client = TestClient(app)

    def make_batch_prediction() -> int:
        response = client.post(
            "/predict-batch",
            json={
                "features_list": [
                    [15.5, 60, 10, 9, 3, 8, 1],
                    [20, 65, 5, 10, 2, 7, 0],
                    [10, 50, 15, 14, 5, 12, 1],
                ]
            },
        )
        return response.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_batch_prediction) for _ in range(10)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert all(status in (200, 503) for status in results), (
        "All batch predictions should return 200 or 503"
    )
    assert len(results) == 10, "All requests should complete"


def test_request_latency() -> None:
    """Measure and validate request latency under sustained load."""
    client = TestClient(app)
    num_requests = 50
    latencies: list[float] = []

    for _ in range(num_requests):
        start = time.time()
        response = client.get("/health")
        latency = time.time() - start
        latencies.append(latency)
        assert response.status_code == 200

    avg_latency = sum(latencies) / len(latencies)
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]

    assert avg_latency < 0.1, f"Average latency {avg_latency:.3f}s should be < 100ms"
    assert p95_latency < 0.5, f"P95 latency {p95_latency:.3f}s should be < 500ms"
