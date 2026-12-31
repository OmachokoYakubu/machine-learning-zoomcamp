# ⚙️ MillGuard: Industrial CNC Predictive Maintenance & Risk-Optimal Dispatch

**DataTalks.Club Machine Learning Zoomcamp 2026 — Capstone Project 1**  
* **Author:** Omachoko Yakubu  
* **Repository Path:** [`machine-learning-zoomcamp/capstone-1`](./)  
* **Dataset:** [UCI #601 — AI4I 2020 Predictive Maintenance Dataset (`ai4i2020.csv`, 10,000 cycles)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)  
* **CI / Docker / Kubernetes E2E Workflow:** [`.github/workflows/capstone-1-ci.yml`](../.github/workflows/capstone-1-ci.yml)

![MillGuard CNC Predictive Maintenance Console](./docs/images/ui_telemetry_console.png)

---

## 📋 ML Zoomcamp Rubric Compliance Matrix (16 / 16 Points)

| Rubric Criterion | Max Points | Implementation & Verification Evidence |
| :--- | :---: | :--- |
| **1. Problem Description** | **2 / 2** | Industrial CNC predictive maintenance framing, asymmetric cost model (\$180 preventive vs \$4,500 breakdown), and strict target-leakage audit in [Section 1](#1-problem-description--economic-decision-model) |
| **2. Exploratory Data Analysis (EDA)** | **2 / 2** | Full schema/BOM/null/range audit, severe class imbalance (`3.39%`), failure-mode anomalies (`9` unattributed failures, `18` uncoupled `RNF` flags, `24` multi-mode failures), physical boundary plots, correlations, and Mutual Information in [`notebook.ipynb`](./notebook.ipynb) |
| **3. Model Training & Tuning** | **3 / 3** | Trained and tuned **5 distinct model families** (**Logistic Regression**, **Random Forest**, **MLP Neural Network** across 1/2/3-layer architectures + L2/LR tuning, **LightGBM**, and **XGBoost**) + 5-fold Stratified CV (`Test PR-AUC = 0.8744`, `ROC-AUC = 0.9865`, **`79.9%` cost savings**) |
| **4. Exporting Notebook to Script** | **1 / 1** | Modular [`model.py`](./model.py) + standalone CLI [`train.py`](./train.py) exporting checksummed [`artifacts/model.bin`](./artifacts/model.bin) and [`artifacts/model.onnx`](./artifacts/model.onnx) (verified numerical parity `< 1e-6`) |
| **5. Reproducibility** | **1 / 1** | Committed dataset [`data/ai4i2020.csv`](./data/ai4i2020.csv) + SHA-256 verified downloader [`scripts/download_data.py`](./scripts/download_data.py); deterministic seeds (`42`); fully executed [`notebook.ipynb`](./notebook.ipynb) |
| **6. Model Deployment** | **1 / 1** | FastAPI service [`predict.py`](./predict.py) powered by **ONNX Runtime** (with pickle parity fallback) serving interactive console (`GET /`), `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`, plus AWS Lambda serverless handler [`lambda_function.py`](./lambda_function.py) |
| **7. Dependency & Env Management** | **2 / 2** | Locked [`pyproject.toml`](./pyproject.toml) + [`uv.lock`](./uv.lock) + [`requirements.txt`](./requirements.txt) with virtual environment setup & activation instructions in [Section 5](#5-dependency--virtual-environment-setup) |
| **8. Containerization** | **2 / 2** | Production FastAPI [`Dockerfile`](./Dockerfile), AWS Lambda ONNX [`Dockerfile.lambda`](./Dockerfile.lambda), and [`docker-compose.yml`](./docker-compose.yml) with build/run/smoke commands in [Section 6](#6-containerization-docker-compose--aws-lambda) |
| **9. Cloud & Kubernetes Deployment** | **2 / 2** | Declarative Kustomize manifests in [`k8s/`](./k8s/) (2-replica Deployment with probes, ClusterIP Service, CPU HPA `2–6` pods), Render & Cloud Run IaC ([`render.yaml`](./render.yaml), [`scripts/deploy_cloud_run.sh`](./scripts/deploy_cloud_run.sh)), automated **Kind Kubernetes E2E CI**, and live console/API screenshots |

---

## 1. Problem Description & Economic Decision Model

Precision CNC milling cells operate under tight machining tolerances where unplanned spindle breakdowns are dramatically more expensive than scheduled preventive tool changes:

* **Preventive Inspection / Tool Swap (`FP` or `TP`):** **\$180** per intervention (short planned pause + cutting insert replacement).
* **Unplanned Machine Breakdown (`FN`):** **\$4,500** per event (scrapped aerospace/automotive workpiece, spindle repair, and emergency production line stoppage — a **25:1** cost asymmetry).
* **Severe Class Imbalance:** Only **`3.39%`** (`339 / 10,000`) of machining cycles fail. A naive "always healthy" classifier achieves `96.61%` accuracy while losing **\$306,000** per 2,000 cycles in reactive breakdowns.

### How MillGuard Solves This
**MillGuard** ingests 6 real-time CNC telemetry sensors (`Type`, ambient air temperature, spindle process temperature, rotational speed, cutting torque, cumulative tool wear), computes **16 leak-free physics-informed features**, scores failure probability via **ONNX Runtime**, and maps each cycle into a **4-Tier Shop-Floor Dispatch Action** using the validation-optimized cost threshold (`0.10`):

| Predicted Failure Probability | Risk Tier | Recommended Shop-Floor Action |
| :--- | :--- | :--- |
| `< 0.08` | `normal_run` | Continue normal CNC production schedule; no maintenance required |
| `0.08 – 0.099` | `schedule_inspection` | Elevated watch; queue spindle/coolant check at next shift break |
| `0.10 – 0.649` | `replace_tool_soon` | Cost-optimal intervention triggered; swap cutting tool before next batch |
| `>= 0.65` | `immediate_halt` | Critical risk; pause spindle after current cut and inspect coolant/load |

---

## 2. Dataset & Strict Target-Leakage Prevention

* **Source:** [UCI Machine Learning Repository #601 — AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (*Matzka, 2020*).
* **Committed File:** [`data/ai4i2020.csv`](./data/ai4i2020.csv) (`10,000` cycles, `14` columns, `522,048` bytes, SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`).
* **UTF-8 BOM Handling:** The raw UCI CSV starts with a UTF-8 BOM (`\ufeffUDI`); [`model.py`](./model.py) loads it cleanly with `encoding="utf-8-sig"`.
* **Strict Leakage Guard:** Raw records include identifiers (`UDI`, `Product ID`) and 5 post-hoc diagnostic failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). Using any failure-mode column as an input feature would leak the target label. [`model.py`](./model.py) unconditionally strips all 7 identifier/leakage columns, and [`tests/test_millguard.py`](./tests/test_millguard.py) asserts zero leakage on every CI run.

---

## 3. Exploratory Data Analysis & Physics Feature Insights (`notebook.ipynb`)

All EDA steps, statistics, and plots are fully executed in [`notebook.ipynb`](./notebook.ipynb):

1. **Zero Missing Values, Strong Class Imbalance:** `0` nulls across all `10,000` rows; `9,661` healthy (`96.61%`) vs `339` failures (`3.39%`).
2. **Real-Data Label Anomalies Discovered:**
   * **`9` Unattributed Failures:** `Machine failure == 1` while all 5 sub-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are `0`.
   * **`18` Uncoupled Random-Failure Flags:** `18` of `19` rows with `RNF == 1` have `Machine failure == 0` (independent stochastic injection documented by Matzka 2020).
   * **`24` Compound Multi-Mode Failures:** Cycles simultaneously breaching ≥ 2 physical failure envelopes (e.g., high torque + worn tool triggering both `PWF` and `OSF`).
3. **Quality-Tier Risk Stratification:** Low-tier parts (`L`, 60% of volume) fail at **`3.92%`**, compared to **`2.77%`** for `M` (30%) and **`2.09%`** for `H` (10%) — a **1.87×** risk gap.
4. **Domain Physics Engineering Unlocks Non-Linear Boundaries:**
   * Thermal differential $\Delta T = T_{\text{process}} - T_{\text{air}}$ isolates Heat Dissipation failures ($\Delta T < 8.6\text{ K}$ at $< 1{,}380\text{ rpm}$).
   * Mechanical power $P = \tau \cdot \frac{2\pi \cdot \text{rpm}}{60}$ and `power_deviation_w = |P - 6250|` expose both low-power and high-power overload tails (`< 3,500 W` / `> 9,000 W`).
   * Overstrain index $\text{ToolWear} \times \text{Torque}$ captures tier-dependent structural fatigue (`11,000 / 12,000 / 13,000 min·Nm`).
   * **7 of the top 10 most important features** in the champion model are physics-engineered terms (`torque_to_speed_ratio`, `power_deviation_w`, `mechanical_power_w`, `overstrain_nm_min`, `wear_to_speed_ratio`, `temp_ratio`, `temp_diff_k`).

![EDA Physical Failure Boundaries](./docs/images/eda_physics_boundaries.png)

![Feature Correlations & Mutual Information](./docs/images/eda_correlations_mi.png)

---

## 4. Model Selection, Tuning, 5-Fold CV & Held-Out Test Results

Using a deterministic stratified **60% Train (`6,000`) / 20% Validation (`2,000`) / 20% Test (`2,000`)** split (`random_state=42`), five distinct model families (linear, bagged trees, multi-layer neural network, leaf-wise GBDT, and depth-wise GBDT) were trained and hyperparameter-tuned:

| Rank | Model Family | Best Tuned Hyperparameters | Val PR-AUC ↑ | Val ROC-AUC ↑ | Val F1 | Val Cost Savings |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1 ★** | **Random Forest (Champion)** | `n_estimators=140`, `max_depth=10`, `min_samples_leaf=2`, `balanced_subsample` | **`0.8665`** | `0.9778` | `0.4342` | **`83.2%`** |
| **2** | **XGBoost** | `n_estimators=220`, `lr=0.05`, `max_depth=4`, `min_child_weight=2`, `scale_pos_weight=5` | `0.8514` | **`0.9794`** | `0.5316` | `82.7%` |
| **3** | **LightGBM** | `n_estimators=220`, `lr=0.05`, `num_leaves=20`, `min_child_samples=12` | `0.8477` | `0.9746` | **`0.7820`** | `72.7%` |
| **4** | **MLP Neural Network** | `hidden_layers=(96, 48)`, `alpha=1e-3`, `lr=3e-3` (tuned vs `(64,)` & `(96, 48, 24)`) | `0.7383` | `0.9630` | `0.4810` | `73.9%` |
| **5** | **Logistic Regression** | `C=0.05`, `class_weight="balanced"`, `StandardScaler` | `0.4516` | `0.9120` | `0.3052` | `64.8%` |

### Final Champion Generalization & ONNX Runtime Verification (`train.py`)
* **5-Fold Stratified CV (`full_train`, 8,000 cycles):** `PR-AUC = 0.9034 ± 0.0293` · `ROC-AUC = 0.9793 ± 0.0115` · OOF Cost-Optimal Threshold = **`0.10`** (`83.6%` OOF cost savings).
* **Untouched Held-Out Test Set (`2,000` cycles, `68` true failures):**
  * **`PR-AUC = 0.8744`** · **`ROC-AUC = 0.9865`**
  * **Confusion Matrix (`thr = 0.10`):** `TP = 62` (`91.2%` Recall), `FN = 6`, `FP = 130`, `TN = 1,802` (`Precision = 32.3%`, `F1 = 0.4769`).
  * **Financial Impact:** Cuts maintenance + breakdown cost from **\$306,000** (reactive baseline) to **\$61,560** — saving **\$244,440 (`79.9%`)** per 2,000 cycles.
* **Exported Artifacts & Parity:**
  * [`artifacts/model.bin`](./artifacts/model.bin) (`sha256: 3c7f74900a6f2d381f1c37e8ddc8daa9e0b18140a401b46d334c451b12408add`)
  * [`artifacts/model.onnx`](./artifacts/model.onnx) (`857 KB`, `sha256: cb5f9ee4184cc157400259d8cf2e72acb1df31352b92515524dbce481c2f5b0d`, max probability delta vs native scikit-learn: **`9.30e-07`**).

![Model Comparison & Held-Out Test Diagnostics](./docs/images/model_comparison_diagnostics.png)

---

## 5. Dependency & Virtual Environment Setup

### Option A: Using `uv` (Recommended — Fast & Locked)
```bash
cd capstone-1

# 1. Create .venv and install exact locked dependencies from uv.lock
uv sync --locked

# 2. Activate the virtual environment
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### Option B: Using Standard `venv` + `pip`
```bash
cd capstone-1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Dataset Verification, Training, Tests & Live Service
```bash
# Verify dataset SHA-256 (or download fresh from UCI #601)
python scripts/download_data.py

# Train & tune all 5 families, run 5-fold CV, export model.bin + model.onnx & diagnostic plots
python train.py

# Run full unit, leakage, ONNX parity, Lambda, and FastAPI integration test suite
pytest -v

# Start FastAPI inference service & interactive Telemetry Console on port 9696
uvicorn predict:app --host 0.0.0.0 --port 9696
```

### Query the Live API (`http://127.0.0.1:9696`)
Open **`http://127.0.0.1:9696/`** for the interactive Telemetry Console, **`http://127.0.0.1:9696/docs`** for Swagger OpenAPI docs, or test via `curl`:

```bash
curl -s -X POST http://127.0.0.1:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "product_type": "L",
    "air_temp_k": 303.4,
    "process_temp_k": 311.2,
    "rotational_speed_rpm": 1290.0,
    "torque_nm": 63.0,
    "tool_wear_min": 218.0
  }'
```

![Swagger OpenAPI Documentation](./docs/images/swagger_api_docs.png)

---

## 6. Containerization (Docker, Compose & AWS Lambda)

### A. Production FastAPI Container (`Dockerfile`)
Packages `python:3.12-slim-bookworm`, locked runtime dependencies (`uv sync --locked --no-dev`), ONNX Runtime + pickle artifacts, interactive UI, and a built-in `HEALTHCHECK`:

```bash
cd capstone-1

# Build & run standalone container
docker build -t millguard-api:latest .
docker run --rm -p 9696:9696 millguard-api:latest

# Or launch via Docker Compose
docker compose up --build -d

# Execute end-to-end HTTP smoke test (health, healthy/risky predictions, ONNX vs pickle parity, batch)
python smoke_test.py --url http://127.0.0.1:9696
```

### B. Serverless AWS Lambda ONNX Container (`Dockerfile.lambda`)
Uses `public.ecr.aws/lambda/python:3.12` with only `onnxruntime`, `numpy`, `pandas`, [`lambda_function.py`](./lambda_function.py), and [`artifacts/model.onnx`](./artifacts/model.onnx) (no scikit-learn/XGBoost/LightGBM required at runtime):

```bash
docker build -f Dockerfile.lambda -t millguard-lambda:latest .
docker run --rm -p 9000:8080 millguard-lambda:latest
```

---

## 7. Kubernetes Cluster & Cloud Deployment

### A. Kubernetes Deployment (`k8s/` + Kind / EKS / GKE)
Declarative Kustomize manifests in [`k8s/`](./k8s/) provision a 2-replica [`deployment.yaml`](./k8s/deployment.yaml) with HTTP readiness/liveness probes, ClusterIP [`service.yaml`](./k8s/service.yaml), and CPU-based [`hpa.yaml`](./k8s/hpa.yaml) (`2–6` pods at `70%` utilization):

```bash
cd capstone-1
kind create cluster --name millguard-k8s
docker build -t millguard-api:ci .
kind load docker-image millguard-api:ci --name millguard-k8s
kubectl apply -k k8s/
kubectl rollout status deployment/millguard-api --timeout=120s
kubectl port-forward svc/millguard-api 19696:80 &
python smoke_test.py --url http://127.0.0.1:19696
```

This entire Docker build → container smoke test → `kind` Kubernetes cluster deploy → live port-forwarded Service smoke test runs automatically in GitHub Actions via [`.github/workflows/capstone-1-ci.yml`](../.github/workflows/capstone-1-ci.yml).

### B. Managed Cloud Deployment (Render & Google Cloud Run)
* **Render Blueprint:** [`render.yaml`](./render.yaml) builds and deploys the containerized service with `/health` monitoring.
* **Google Cloud Run:** [`scripts/deploy_cloud_run.sh`](./scripts/deploy_cloud_run.sh) deploys directly from source and executes `smoke_test.py` against the live HTTPS endpoint:
  ```bash
  GCP_PROJECT_ID=your-project-id ./scripts/deploy_cloud_run.sh
  ```

---

## 8. Project Structure

```text
capstone-1/
├── README.md                              # Full project documentation & 16/16 rubric matrix
├── notebook.ipynb                         # Executed EDA, physics feature & 5-model selection notebook
├── model.py                               # Leakage guards, 16-feature physics pipeline & cost economics
├── train.py                               # 5-family tuning CLI, 5-fold CV, pickle + ONNX export
├── predict.py                             # FastAPI ONNX/pickle inference API + UI server
├── lambda_function.py                     # AWS Lambda serverless ONNX Runtime handler
├── smoke_test.py                          # End-to-end HTTP + ONNX parity verifier
├── Dockerfile                             # Production FastAPI container
├── Dockerfile.lambda                      # Serverless AWS Lambda ONNX container
├── docker-compose.yml                     # Local container orchestration
├── pyproject.toml / uv.lock / requirements.txt
├── Makefile                               # One-command install/data/train/test/docker/k8s helpers
├── render.yaml                            # Render cloud IaC blueprint
├── data/ai4i2020.csv                      # Committed UCI #601 dataset (SHA-256 verified)
├── artifacts/                             # Exported model.bin, model.onnx, metrics.json
├── k8s/                                   # Deployment, ClusterIP Service, HPA, Kustomization
├── scripts/                               # download_data.py, deploy_cloud_run.sh, build_notebook.py
├── static/index.html                      # Interactive CNC Telemetry & Dispatch Console
├── tests/test_millguard.py                # Unit, leakage, ONNX parity, FastAPI & Lambda pytest suite
└── docs/images/                           # EDA plots, model diagnostics, live UI & Swagger screenshots
```
