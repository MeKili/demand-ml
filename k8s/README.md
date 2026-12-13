# Kubernetes Deployment

Production-ready Kubernetes manifests for deploying the `demand-ml` service with auto-scaling, configuration management, and ingress routing.

## Prerequisites

- Kubernetes cluster (1.19+, 1.24+ for HPA v2)
- `kubectl` CLI configured to access the cluster
- Docker image built and available: `demand-ml:latest`
- (Optional) NGINX Ingress Controller for external access

## Manifests

- **deployment.yaml**: 2 replicas (auto-scales via HPA), rolling updates, liveness/readiness probes
- **service.yaml**: ClusterIP service on port 80
- **configmap.yaml**: Environment configuration (DATA_DIR, MODEL_DIR, MLFLOW_TRACKING_URI, etc.)
- **hpa.yaml**: HorizontalPodAutoscaler scales 2–10 replicas on CPU (70%) and memory (80%) utilization
- **ingress.yaml**: Ingress for external HTTP access (requires NGINX controller)

## Quick Start

### 1. Build and push the Docker image

```bash
docker build -t demand-ml:latest .
docker tag demand-ml:latest <your-registry>/demand-ml:latest
docker push <your-registry>/demand-ml:latest
```

Update `deployment.yaml` image reference if using a private registry.

### 2. Apply the manifests

```bash
kubectl apply -f k8s/
```

This deploys:
- **ConfigMap**: Application settings
- **Deployment**: 2 replicas, rolling updates, health checks (liveness + readiness)
- **Service**: ClusterIP exposing port 80 → 8000
- **HPA**: Auto-scales to 10 replicas under load
- **Ingress**: External HTTP routing (update hostname in ingress.yaml)

### 3. Verify the deployment

```bash
kubectl get pods -l app=demand-ml
kubectl get svc demand-ml
kubectl get hpa demand-ml
kubectl logs -l app=demand-ml -f
```

### 4. Test the service

Port-forward to access locally:

```bash
kubectl port-forward svc/demand-ml 8000:80
curl http://localhost:8000/health
```

## Configuration

### ConfigMap (`configmap.yaml`)

Edit to customize environment variables:
- **DATA_DIR**: Cached data directory (default: `/data`)
- **MODEL_DIR**: Trained models directory (default: `/models`)
- **MLFLOW_TRACKING_URI**: MLflow backend (default: `file:./mlruns`)

### Auto-Scaling (`hpa.yaml`)

Scales 2–10 replicas based on:
- CPU utilization > 70%
- Memory utilization > 80%

Adjust thresholds or replica limits as needed for your workload.

### Ingress (`ingress.yaml`)

Update the hostname to match your domain:
```yaml
- host: demand-ml.example.com
```

Requires NGINX Ingress Controller. For local testing, use port-forward instead.

## Health Checks

The deployment includes:

- **Liveness probe**: Restarts unhealthy pods (30s initial delay, 10s interval)
- **Readiness probe**: Marks pods ready when `/health` responds (10s initial delay, 5s interval)

## Monitoring

Pod annotations enable Prometheus scraping:

```yaml
prometheus.io/scrape: "true"
prometheus.io/port: "8000"
prometheus.io/path: "/metrics"
```

Configure your Prometheus ServiceMonitor or scrape config to target these pods.

## Cleanup

Remove all resources:

```bash
kubectl delete -f k8s/
```

## Production Hardening

### Persistent Volumes

Replace `emptyDir` volumes in `deployment.yaml` with PersistentVolumeClaims:

```yaml
volumes:
- name: models
  persistentVolumeClaim:
    claimName: demand-ml-models
- name: data
  persistentVolumeClaim:
    claimName: demand-ml-data
```

Create matching PVCs with appropriate storage classes.

### MLflow Backend

File-based MLflow (`file:./mlruns`) is suitable for development. For production:

```yaml
# In configmap.yaml, set:
MLFLOW_TRACKING_URI: "postgresql://user:pass@postgres:5432/mlflow"
```

Requires a PostgreSQL instance. See [../ROADMAP.md](../ROADMAP.md) for setup details.

### Networking

- By default, service is internal (ClusterIP).
- Enable Ingress for external access (see `ingress.yaml`).
- Use NetworkPolicies to restrict traffic between pods.
