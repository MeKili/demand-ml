"""Load testing for demand-ml API using Locust.

Usage:
    # Interactive web UI on http://localhost:8089
    uv run locust -f loadtest.py

    # Headless mode: 10 users, 2 spawn rate, 5 minute test
    uv run locust -f loadtest.py --headless -u 10 -r 2 --run-time 5m --host http://localhost:8000
"""

from locust import HttpUser, between, task


class DemandMLUser(HttpUser):
    """Simulated user making requests to demand-ml API."""

    wait_time = between(0.5, 2.0)
    host = "http://localhost:8000"

    @task(3)
    def predict_single(self) -> None:
        """Test single prediction endpoint (3x more frequent)."""
        payload = {
            "features": [15.5, 60, 10, 9, 3, 8, 1],
        }
        with self.client.post(
            "/predict",
            json=payload,
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")

    @task(1)
    def predict_batch(self) -> None:
        """Test batch prediction endpoint."""
        payload = {
            "features_list": [
                [15.5, 60, 10, 9, 3, 8, 1],
                [20.0, 50, 15, 12, 4, 7, 0],
                [10.0, 70, 5, 6, 2, 10, 1],
            ],
        }
        with self.client.post(
            "/predict-batch",
            json=payload,
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")

    @task(1)
    def health_check(self) -> None:
        """Health check endpoint."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")
