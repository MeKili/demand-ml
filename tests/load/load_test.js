import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

const errorRate = new Rate('errors');
const healthCheckDuration = new Trend('health_check_duration');
const predictDuration = new Trend('predict_duration');
const batchPredictDuration = new Trend('batch_predict_duration');
const driftCheckDuration = new Trend('drift_check_duration');

export const options = {
  stages: [
    { duration: '10s', target: 10 },
    { duration: '30s', target: 50 },
    { duration: '30s', target: 100 },
    { duration: '10s', target: 0 },
  ],
  thresholds: {
    'http_req_duration': ['p(95)<500', 'p(99)<1000'],
    'http_req_failed': ['rate<0.1'],
  },
};

export default function () {
  const headers = { 'Content-Type': 'application/json' };

  const healthRes = http.get(`${BASE_URL}/health`);
  healthCheckDuration.add(healthRes.timings.duration);
  check(healthRes, {
    'health status is 200': (r) => r.status === 200,
    'health response valid': (r) => r.json('status') === 'ok',
  }) || errorRate.add(1);

  const predictPayload = JSON.stringify({
    features: [15.5, 60, 10, 9, 3, 8, 1],
  });
  const predictRes = http.post(`${BASE_URL}/predict`, predictPayload, {
    headers,
  });
  predictDuration.add(predictRes.timings.duration);
  check(predictRes, {
    'predict status is 200': (r) => r.status === 200,
    'predict response has demand': (r) =>
      r.json('predicted_demand') !== null &&
      typeof r.json('predicted_demand') === 'number',
  }) || errorRate.add(1);

  const batchPayload = JSON.stringify({
    features_list: [
      [15.5, 60, 10, 9, 3, 8, 1],
      [20, 65, 5, 10, 2, 7, 0],
      [10, 50, 15, 14, 5, 12, 1],
    ],
  });
  const batchRes = http.post(`${BASE_URL}/predict-batch`, batchPayload, {
    headers,
  });
  batchPredictDuration.add(batchRes.timings.duration);
  check(batchRes, {
    'batch predict status is 200': (r) => r.status === 200,
    'batch predict returns 3 predictions': (r) =>
      Array.isArray(r.json('predictions')) && r.json('predictions').length === 3,
  }) || errorRate.add(1);

  const driftPayload = JSON.stringify({
    reference_features: [
      [15.5, 60, 10, 9, 3, 8, 1],
      [20, 65, 5, 10, 2, 7, 0],
    ],
    current_features: [
      [15.5, 60, 10, 9, 3, 8, 1],
      [20, 65, 5, 10, 2, 7, 0],
    ],
    psi_threshold: 0.1,
  });
  const driftRes = http.post(`${BASE_URL}/drift-check`, driftPayload, {
    headers,
  });
  driftCheckDuration.add(driftRes.timings.duration);
  check(driftRes, {
    'drift check status is 200': (r) => r.status === 200,
    'drift check returns has_drift': (r) =>
      typeof r.json('has_drift') === 'boolean',
  }) || errorRate.add(1);

  sleep(1);
}
