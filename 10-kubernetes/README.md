# Module 10: Kubernetes and Model Serving (Homework 10)

**Course Portal Form:** [ML Zoomcamp 2026 — Homework 10](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw10)  
**Serving Artifact:** Homework 5 Lead-Scoring API (`../05-deployment`, image `zoomcamp-model:2026-hw10`, `pipeline.bin` SHA-256 `1646bbdcd38d4f044da6b630c5b332c93a314245a8c21929011c42de51f629f1`)  
**Local Tooling Versions (`Q2` Diagnostic):**
- `kind`: `kind version 0.32.0`
- `kubectl`: `Client Version: v1.35.2` (`Kustomize Version: v5.7.1`)

---

## 1. Verified Homework 10 Solutions

| # | Question | Verification Evidence | Submitted Answer |
| :---: | :--- | :--- | :--- |
| **Q1** | **Local Container & K8s `conversion_probability`** | `q6_test.py` -> `{'conversion_probability': 0.769799..., 'conversion': True}` (3dp, tol `±0.005`) | **`0.770`** |
| **Q2** | **Environment Check (`kind` / `kubectl`)** | `kind version 0.32.0` · `kubectl Client Version: v1.35.2` *(diagnostic, ungraded)* | *Recorded above* |
| **Q3** | **Smallest Deployable Unit in Kubernetes** | Core Kubernetes workload primitive | **`Pod`** |
| **Q4** | **Default `kubernetes` Service `TYPE`** | `kubectl get services --context kind-mlzoomcamp-2026` -> `kubernetes   ClusterIP` | **`ClusterIP`** |
| **Q5** | **Load Local Docker Image into `kind`** | `kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026` | **`kind load docker-image`** |
| **Q6** | **Container Port in `deployment.yaml`** | `ports: [{containerPort: 9696}]` + readinessProbe `/health:9696` | **`9696`** |
| **Q7** | **Service Selector in `service.yaml`** | `spec.selector: {app: subscription}` (`ClusterIP`, `80 -> 9696`) | **`app: subscription`** |
| **Q8** | **HPA `maxReplicas` in `hpa.yaml`** | `autoscaling/v2` `HorizontalPodAutoscaler` (`minReplicas: 1`, `maxReplicas: 3`) | **`3`** |

---

## 2. End-to-End Kind Cluster Reproduction (Verified in GitHub Actions)

```bash
# 1. Build the 2026 lead-scoring container image
cd ../05-deployment
docker build -t zoomcamp-model:2026-hw10 .

# 2. Create the named kind cluster and load the local image
cd ../10-kubernetes
kind create cluster --name mlzoomcamp-2026
kubectl get services --context kind-mlzoomcamp-2026
kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026

# 3. Deploy Deployment, Service, and HPA
kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026
kubectl rollout status deployment/subscription --context kind-mlzoomcamp-2026
kubectl apply -f service.yaml --context kind-mlzoomcamp-2026
kubectl apply -f hpa.yaml --context kind-mlzoomcamp-2026
kubectl get hpa subscription-hpa --context kind-mlzoomcamp-2026

# 4. Forward port 9696:80 and run q6_test.py
kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026 &
python3 ../05-deployment/q6_test.py

# 5. Clean up
kind delete cluster --name mlzoomcamp-2026
```

