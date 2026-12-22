# demand-ml Helm Chart

Helm chart for `demand-ml`, a production ML service for urban bike-share demand forecasting.

## Installation

### Prerequisites

- Kubernetes cluster (1.19+)
- Helm 3+
- Docker image `demand-ml:latest` available in your cluster

### Quick Install

```bash
helm install demand-ml ./helm/demand-ml
```

### Custom Configuration

Override default values:

```bash
helm install demand-ml ./helm/demand-ml \
  --set replicaCount=3 \
  --set image.tag=0.1.0 \
  --set ingress.host=ml.example.com
```

### Using values.yaml

Create a custom `values.yaml`:

```yaml
replicaCount: 3
ingress:
  enabled: true
  host: ml.example.com
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
```

Install with custom values:

```bash
helm install demand-ml ./helm/demand-ml -f custom-values.yaml
```

## Configuration

### Common Parameters

| Key | Default | Description |
|-----|---------|-------------|
| `replicaCount` | `2` | Number of pods |
| `image.repository` | `demand-ml` | Image repository |
| `image.tag` | `latest` | Image tag |
| `image.pullPolicy` | `IfNotPresent` | Image pull policy |

### Service & Ingress

| Key | Default | Description |
|-----|---------|-------------|
| `service.type` | `ClusterIP` | Service type |
| `service.port` | `80` | Service port |
| `ingress.enabled` | `true` | Enable Ingress |
| `ingress.className` | `nginx` | Ingress class |
| `ingress.host` | `demand-ml.example.com` | Ingress host |

### Application Configuration

| Key | Default | Description |
|-----|---------|-------------|
| `config.dataDir` | `/data` | Data directory path |
| `config.modelDir` | `/models` | Model directory path |
| `config.modelFilename` | `baseline.joblib` | Model filename |
| `config.mlflowTrackingUri` | `file:./mlruns` | MLflow tracking URI |

### Autoscaling

| Key | Default | Description |
|-----|---------|-------------|
| `autoscaling.enabled` | `true` | Enable HPA |
| `autoscaling.minReplicas` | `2` | Minimum replicas |
| `autoscaling.maxReplicas` | `10` | Maximum replicas |
| `autoscaling.targetCPUUtilizationPercentage` | `70` | CPU threshold |

### Resources

| Key | Default | Description |
|-----|---------|-------------|
| `resources.requests.cpu` | `100m` | CPU request |
| `resources.requests.memory` | `256Mi` | Memory request |
| `resources.limits.cpu` | `500m` | CPU limit |
| `resources.limits.memory` | `512Mi` | Memory limit |

## Upgrade

```bash
helm upgrade demand-ml ./helm/demand-ml
```

## Uninstall

```bash
helm uninstall demand-ml
```

## Validation

Verify the deployment:

```bash
kubectl get pods -l app.kubernetes.io/name=demand-ml
kubectl logs -l app.kubernetes.io/name=demand-ml
kubectl port-forward svc/demand-ml 8000:80
curl http://localhost:8000/health
```

## See Also

- [demand-ml README](../../README.md)
- [Kubernetes manifests](../../k8s/)
