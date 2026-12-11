# Load Testing

This directory contains load testing scripts to validate the API performance under realistic concurrent load.

## Python-Based Load Tests

Run the Python load tests as part of the standard test suite:

```bash
uv run pytest tests/test_load.py -v
```

These tests measure:
- Concurrent request handling (health checks, predictions, batch predictions)
- Request latency (average and P95 percentile)
- Error rates under sustained load

## k6 Load Tests

For more advanced load testing, use the k6 script (`load_test.js`).

### Installation

```bash
# macOS
brew install k6

# Linux
sudo apt-get install k6

# Or download from https://k6.io/docs/getting-started/installation
```

### Running the Load Test

Start the API server first:

```bash
# Terminal 1: Start the server
uv run uvicorn demand_ml.serving:app --host 0.0.0.0 --port 8000
```

Then in another terminal, run the load test:

```bash
# Terminal 2: Run load test
k6 run tests/load/load_test.js

# Or specify a custom base URL
BASE_URL=http://my-server:8000 k6 run tests/load/load_test.js
```

### Load Test Stages

The k6 script simulates realistic traffic patterns with four stages:
1. **Warm-up** (10s): Ramp up to 10 concurrent users
2. **Ramp** (30s): Increase to 50 concurrent users
3. **Peak** (30s): Sustain 100 concurrent users
4. **Cool-down** (10s): Ramp down to 0 users

### Thresholds

The test validates:
- P95 response time < 500ms
- P99 response time < 1000ms
- Error rate < 10%

### Endpoints Tested

- **GET /health**: Service health check
- **POST /predict**: Single prediction
- **POST /predict-batch**: Batch predictions (3 samples)
- **POST /drift-check**: Feature drift detection

### Example Output

```
     data_received..................: 94 kB  2.6 kB/s
     data_sent.......................: 72 kB  2.0 kB/s
     http_req_blocked................: avg=2.63ms  min=0s     med=0s      max=58ms    p(90)=0s      p(95)=0s
     http_req_connecting.............: avg=0s      min=0s     med=0s      max=0s      p(90)=0s      p(95)=0s
     http_req_duration...............: avg=38ms    min=5ms    med=35ms    max=89ms    p(90)=50ms    p(95)=65ms
     http_req_failed.................: 0.00%
     http_req_receiving..............: avg=1.26ms  min=0s     med=0s      max=12ms    p(90)=1ms     p(95)=2ms
     http_req_sending................: avg=1.88ms  min=0s     med=0s      max=23ms    p(90)=1ms     p(95)=2ms
     http_req_tls_handshaking........: avg=0s      min=0s     med=0s      max=0s      p(90)=0s      p(95)=0s
     http_req_waiting................: avg=35ms    min=4ms    med=33ms    max=87ms    p(90)=48ms    p(95)=63ms
     http_requests....................: 1200    33.33/s
     iteration_duration..............: avg=1.04s   min=1.02s  med=1.04s   max=1.05s   p(90)=1.04s   p(95)=1.04s
     iterations........................: 1200    33.33/s
     vus..............................: 100     100
     vus_max...........................: 100
```

## Performance Tuning Tips

If latencies or error rates are high:

1. **Check server capacity**: Increase CPU/memory allocation
2. **Connection pooling**: Ensure database connections are pooled
3. **Model inference time**: Profile with `uvicorn --profiler-enable`
4. **Feature bounds validation**: Optimize validator logic if CPU-bound

## CI/CD Integration

Load tests can be run in CI/CD pipelines after deployment:

```yaml
# .github/workflows/load-test.yml
- name: Run load tests
  run: |
    uv run pytest tests/test_load.py -v
```

For extended load testing with k6, consider running in a separate job or as a manual workflow.
