# Homework 10: Kubernetes and Model Serving

Course: [Machine Learning Zoomcamp (2026 Cohort)](https://courses.datatalks.club/ml-zoomcamp-2026)  
Module: **10 - Kubernetes and TensorFlow Serving**

---

## Overview

In this module, we deploy the `05-deployment` lead-scoring FastAPI service (`predict:app`) using Kubernetes manifests (`deployment.yaml`, `service.yaml`, `hpa.yaml`) on a local `kind` cluster (`mlzoomcamp-2026`), verify cluster primitives, service routing, port-forwarding, and `autoscaling/v2` HPA bounds.

---

## Homework Questions & Verified Answers

### Question 1 — Local container schema
- **Answer**: `0.770`
- **Verification**: Running `predict:app` with the locked `05-deployment/uv.lock` environment and executing `python q6_test.py` returned:
  ```json
  {"conversion_probability": 0.769799, "conversion": true}
  ```
  Rounded to three decimal places: `0.770`.

### Question 2 — Environment check
Recorded local tool versions:
```text
kind version 0.27.0
Client Version: v1.36.1
Kustomize Version: v5.8.1
```

### Question 3 — Kubernetes primitives
- **Answer**: `Pod`
- **Reason**: A Pod is the smallest deployable computing unit that Kubernetes creates and manages.

### Question 4 — Default service type
- **Answer**: `ClusterIP`
- **Verification**: `kubectl get services --context kind-mlzoomcamp-2026` returned:
  ```text
  NAME         TYPE        CLUSTER-IP   EXTERNAL-IP   PORT(S)   AGE
  kubernetes   ClusterIP   10.96.0.1    <none>        443/TCP   6s
  ```

### Question 5 — Load the local image
- **Answer**: `kind load docker-image`
- **Command**:
  ```bash
  kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
  ```

### Question 6 — Deploy the API
- **Answer**: `9696`
- **Verification**: `10-kubernetes/deployment.yaml` declares `containerPort: 9696` and `readinessProbe.httpGet.port: 9696` on `/health`.

### Question 7 — Expose the deployment
- **Answer**: `app: subscription`
- **Verification**: `10-kubernetes/service.yaml` routes traffic on port `80` -> `targetPort: 9696` using `selector: app: subscription`, matching the pod template label in `deployment.yaml`.

### Question 8 — HPA configuration
- **Answer**: `3`
- **Verification**: `10-kubernetes/hpa.yaml` (`autoscaling/v2`) sets `minReplicas: 1` and `maxReplicas: 3`, confirmed via `kubectl get hpa subscription-hpa --context kind-mlzoomcamp-2026`.

### Question 9 — Reflection
- Separating the Deployment, `ClusterIP` Service, and `autoscaling/v2` HPA manifests makes local `kind` validation reproducible with `kind load docker-image` and `kubectl port-forward`, while explicit CPU resource requests and `minReplicas`/`maxReplicas` bounds keep scaling behavior predictable.
