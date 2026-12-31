# Machine Learning Zoomcamp 2026: Master Course Playbook

**Student:** Omachoko Yakubu  
**Repository:** [github.com/OmachokoYakubu/machine-learning-zoomcamp](https://github.com/OmachokoYakubu/machine-learning-zoomcamp)  
**Course Portal:** [DataTalks.Club Machine Learning Zoomcamp 2026](https://courses.datatalks.club/ml-zoomcamp-2026/)  

---

## 📅 Cohort 2026 Timeline & Schedule

| Week / Module | Topic | Deadline | Status | Deliverables |
| :--- | :--- | :--- | :---: | :--- |
| **Module 01** | **Introduction to Machine Learning** | 2026-09-21 | **Completed** | Pandas, NumPy, Fuel Efficiency dataset, Matrix Inverse |
| **Module 02** | **Machine Learning for Regression** | 2026-09-28 | **Completed** | Train/Val/Test split, Linear Regression, RMSE, Regularization |
| **Module 03** | **Machine Learning for Classification** | 2026-10-05 | **Completed** | Lead scoring, Logistic Regression, Mutual info, Feature elimination |
| **Module 04** | **Evaluation Metrics for Classification** | 2026-10-12 | **Completed** | ROC AUC, Precision/Recall intersection, F1 max, 5-Fold CV |
| **Module 05** | **Deploying Machine Learning Models** | 2026-10-19 | **Completed** | Pinned artifact inference, FastAPI service, Docker container |
| **Module 06** | **Decision Trees & Ensemble Learning** | 2026-10-26 | **Completed** | Decision trees, Random Forests, XGBoost (`06-trees/`) |
| **Midterm** | **Midterm Project (`BikePulse`)** | 2026-11-16 *(Portal live deadline; Peer review: 2026-11-23)* | **Completed / CI Green** | End-to-end ML project (`midterm-project/`, Test RMSE `38.71`, $R^2=0.9527`) & 3 peer reviews (`midterm-peer-review-evaluations.md`) |
| **Module 08** | **Deep Learning & Neural Networks** | 2026-11-30 | **Completed** | PyTorch Hair Type CNN, deterministic CPU baseline & data augmentation (`08-deep-learning/`) |
| **Module 09** | **Serverless Deep Learning** | 2026-12-07 | **Completed** | ONNX Runtime `1.23.2`, AWS Lambda Python 3.13 container (`09-serverless/`) |
| **Module 10** | **Kubernetes & Model Serving** | 2026-12-14 | **Completed** | `kind` cluster `mlzoomcamp-2026`, Deployment, ClusterIP Service, HPA `maxReplicas=3` (`10-kubernetes/`) |
| **Capstone 1** | **Capstone Project 1 (`MillGuard`)** | 2027-01-04 *(Peer review: 2027-01-11)* | **Ready / Verified** | Industrial CNC predictive maintenance (`capstone-1/`, 5 families, Test PR-AUC `0.8744`, ROC-AUC `0.9865`, ONNX + FastAPI + Lambda + K8s CI) |
| **Capstone 2** | **Capstone Project 2** | 2027-01-18 *(Peer review: 2027-01-25)* | Optional | Second capstone opportunity & peer review |

---

## 📝 Verified Homework Submission Solutions

### Homework 1: Introduction to Machine Learning
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw01](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw01)
* **Dataset:** `car_fuel_efficiency_2026.csv` (10,000 records)

| Question | Topic | Solution / Output | Selected Option | Form ID |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **Pandas Version** | `2.2.3` | Text input: `2.2.3` | `answer_652` |
| **Q2** | **Records Count** | `10000` | **10000** | `radio-653-3` |
| **Q3** | **Fuel Types** | `3` (`['Gasoline', 'Diesel', 'Hybrid']`) | **3** | `radio-654-3` |
| **Q4** | **Missing Values Columns** | `2` (`horsepower` [877], `acceleration` [264]) | **2** | `radio-655-3` |
| **Q5** | **Max Fuel Efficiency (Asia)** | `41.2` mpg | **41.2** | `radio-656-3` |
| **Q6** | **Median Horsepower after Mode Fill** | Median decreased (254.0 $\rightarrow$ 252.0, mode=252.0) | **Yes, it decreased** | `radio-657-2` |
| **Q7** | **Sum of Weights (Linear Regression)** | $w = [0.1364, 0.2327]$, $\sum w = 0.3692$ | **0.369** | `radio-658-2` |

---

### Homework 2: Machine Learning for Regression
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw02](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw02)
* **Dataset:** `car_fuel_efficiency_2026.csv` (`fuel_efficiency_mpg` target)

| Question | Topic | Solution / Output | Selected Option | Form ID |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **Missing Values Column** | `horsepower` (877 missing out of 10,000) | **horsepower** | `radio-659-2` |
| **Q2** | **Median for Horsepower** | `254` | **254** | `radio-660-2` |
| **Q3** | **Filling NAs Comparison** | Mean imputation ($\text{RMSE}=2.202$) is slightly better than Zero ($\text{RMSE}=2.205$) | **With mean** | `radio-661-2` |
| **Q4** | **Best Regularization ($r$)** | Regularization values give identical 4-digit RMSE (2.2053), select smallest $r$ | **0** | `radio-662-1` |
| **Q5** | **RMSE Standard Deviation** | $\sigma = 0.02878 \approx 0.029$ across 10 random seeds `[0..9]` | **0.029** | `radio-663-3` |
| **Q6** | **Test Evaluation ($r=0.001$, seed 9)** | $\text{RMSE}_{\text{test}} = 2.2358 \approx 2.236$ | **2.236** | `radio-664-2` |

---

### Homework 3: Machine Learning for Classification
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw03](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw03)
* **Dataset:** `course_lead_scoring_2026.csv` (`converted` target)

| Question | Topic | Solution / Output | Selected Option | Form ID |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **Mode for `industry`** | `technology` (1,173 records) | **technology** | `radio-665-2` |
| **Q2** | **Biggest Numerical Correlation** | `interaction_count` and `lead_score` ($r = 0.9157$) | **interaction_count and lead_score** | `radio-666-1` |
| **Q3** | **Highest Mutual Information** | `lead_source` ($\text{MI} = 0.0343$) | **lead_source** | `radio-667-3` |
| **Q4** | **Logistic Regression Accuracy** | Validation accuracy $= 0.6450 \approx 0.65$ | **0.65** | `radio-668-2` |
| **Q5** | **Feature Elimination (Smallest Diff)** | Without `number_of_courses_viewed`, accuracy diff is smallest ($+0.0020$) | **number_of_courses_viewed** | `radio-669-2` |
| **Q6** | **Regularization Parameter $C$** | $C = 0.001$ yields highest validation accuracy ($0.645$) | **0.001** | `radio-670-4` |

---

### Homework 4: Evaluation Metrics for Classification
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw04](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw04)
* **Dataset:** `course_lead_scoring_2026.csv` (`converted` target)

| Question | Topic | Solution / Output | Selected Option | Form ID |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **ROC AUC Feature Importance** | `lead_score` ($\text{AUC} = 0.7882$) | **lead_score** | `radio-671-1` |
| **Q2** | **Model ROC AUC on Validation** | Validation $\text{ROC AUC} = 0.7318 \approx 0.732$ | **0.732** | `radio-672-3` |
| **Q3** | **Precision/Recall Intersection** | Intersection occurs at threshold $t = 0.63$ ($|P - R| = 0.0075$) | **0.63** | `radio-673-2` |
| **Q4** | **Maximal F1 Score Threshold** | Maximal $F_1 = 0.7576$ achieved at threshold $t = 0.41$ | **0.41** | `radio-674-2` |
| **Q5** | **5-Fold Cross-Validation Std** | Standard deviation across 5 folds $\sigma = 0.0069 \approx 0.007$ | **0.007** | `radio-675-2` |
| **Q6** | **Hyperparameter Tuning ($C$)** | $C = 0.001$ gives best mean $\text{ROC AUC} = 0.749$ | **0.001** | `radio-676-2` |

---

### Homework 5: Deploying Machine Learning Models
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw05](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw05)
* **Artifact:** `pipeline.bin` (SHA256: `1646bbdcd38d4f044da6b630c5b332c93a314245a8c21929011c42de51f629f1`)

| Question | Topic | Solution / Output | Selected Option / Value | Form ID |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **uv version** | Local setup check | Text: `0.9.16` | `answer_677` |
| **Q2** | **Scikit-Learn Locked Version** | From metadata and pyproject.toml | **1.7.2** | `radio-678-2` |
| **Q3** | **Conversion Probability (Loaded Model)** | Loaded pipeline on Q3 lead: $0.532994 \approx 0.533$ | Text: `0.533` | `answer_679` |
| **Q4** | **Conversion Probability (API)** | FastAPI service on Q4 lead: $0.769799 \approx 0.770$ | Text: `0.770` | `answer_680` |
| **Q5** | **Python Base Image** | Declared in Dockerfile | **python:3.11.15-slim-bookworm** | `radio-681-2` |
| **Q6** | **Conversion Probability (Container)** | Container request on Q4 lead: $0.769799 \approx 0.770$ | Text: `0.770` | `answer_682` |

---

### Homework 6: Decision Trees and Ensemble Learning
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw06](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw06)
* **Dataset:** `car_fuel_efficiency_2026.csv` (`fuel_efficiency_mpg` target, missing values filled with `0`)

| Question | Topic | Solution / Output | Selected Option |
| :--- | :--- | :--- | :--- |
| **Q1** | **Decision Tree Split Feature (`max_depth=1`)** | Single decision stump splits on `model_year <= 78.5` | **`'model_year'`** |
| **Q2** | **Random Forest Validation RMSE (`n_estimators=10`)** | Validation $\text{RMSE} = 1.8371 \approx 1.837$ | **1.837** |
| **Q3** | **Tuning `n_estimators` (`[10, 50, 100, 150]`)** | Lowest validation $\text{RMSE} = 1.7681$ at $n = 100$ | **100** |
| **Q4** | **Tuning `max_depth` (`[10, 15, 20, 25]`)** | Lowest mean $\text{RMSE} = 1.7554$ at $\text{max\_depth} = 10$ | **10** |
| **Q5** | **Most Important Feature (`max_depth=20, n=10`)** | `vehicle_weight` importance $= 0.2039$ | **`vehicle_weight`** |
| **Q6** | **XGBoost Learning Rate (`eta` $\in \{0.3, 0.1\}$)** | $\eta = 0.1$ achieves lower validation $\text{RMSE} = 1.7248$ (vs $1.8265$) | **0.1** |

---

### Homework 8: Neural Networks and Deep Learning
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw08](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08)
* **Dataset:** Hair Type Dataset (`data.zip`, SHA-256: `9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67`, `800` train / `201` test images)
* **Reference Stack:** Python `3.11`, `torch==2.9.0+cpu`, `torchvision==0.24.0+cpu`, `numpy==2.3.3`, `Pillow==11.3.0`, `SEED=42`

| Question | Topic | Raw Reference Output | Submitted Value / Option | Form ID / Name |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | **Loss Function** | Single logit output + stable sigmoid-BCE | **`nn.BCEWithLogitsLoss()`** | `radio-689-2` (`answer_689`) |
| **Q2** | **Total Trainable Parameters** | $896 + 20,072,512 + 65 = 20,073,473$ | **`20073473`** | `radio-690-4` (`answer_690`) |
| **Q3** | **Median Baseline Training Accuracy** | $\text{median} = 0.808125$ (2 decimal places) | **`0.81`** | `answer_691` |
| **Q4** | **Baseline Training Loss Std (`ddof=0`)** | $\sigma = 0.139341$ (3 decimal places) | **`0.139`** | `answer_692` |
| **Q5** | **Mean Augmented Evaluation Loss** | $\mu = 0.575419$ (3 decimal places) | **`0.575`** | `answer_693` |
| **Q6** | **Mean Augmented Eval Accuracy (Epochs 6–10)** | $\mu = 0.723383$ (2 decimal places) | **`0.72`** | `answer_694` |

---

### Homework 9: Serverless Deep Learning
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw09](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw09)
* **Frozen Assets:** `hair_classifier_v1.onnx` (`2b1adcb5...`), `hair_classifier_v1.onnx.data` (`6ba88582...`), `sample.jpeg` (`6b3ae400...`)

| Question | Topic | Raw Output / Evidence | Submitted Value / Option |
| :--- | :--- | :--- | :--- |
| **Q1** | **ONNX Output Node Name** | `session.get_outputs()[0].name` | **`output`** |
| **Q2** | **Target Size in `prepare_image`** | Bilinear resize dimensions | **`200x200`** |
| **Q3** | **First R-Channel Value (`tensor[0,0,0,0]`)** | `-1.05616927` (3dp, tol `±0.01`) | **`-1.056`** |
| **Q4** | **Local ONNX Inference Probability** | `0.72769666` (3dp, tol `±0.02`) | **`0.728`** |
| **Q5** | **Lambda Dockerfile Base Image** | `Dockerfile` line 1 | **`public.ecr.aws/lambda/python:3.13`** |
| **Q6** | **Containerized Lambda `straight_probability`** | `0.727697` (3dp, tol `±0.02`) | **`0.728`** |

---

### Homework 10: Kubernetes and Model Serving
* **Portal Link:** [courses.datatalks.club/ml-zoomcamp-2026/homework/hw10](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw10)
* **Local Tooling:** `kind version 0.32.0` · `kubectl Client Version: v1.35.2`

| Question | Topic | Verification Evidence | Submitted Value / Option |
| :--- | :--- | :--- | :--- |
| **Q1** | **Local & K8s `conversion_probability`** | `q6_test.py` -> `0.769799` (3dp, tol `±0.005`) | **`0.770`** |
| **Q2** | **Environment Check (`kind` / `kubectl`)** | Setup diagnostic (not graded) | `kind 0.32.0` / `kubectl v1.35.2` |
| **Q3** | **Smallest Deployable Kubernetes Unit** | Core workload primitive | **`Pod`** |
| **Q4** | **Default `kubernetes` Service `TYPE`** | `kubectl get services` | **`ClusterIP`** |
| **Q5** | **Load Local Image into `kind`** | `kind load docker-image zoomcamp-model:2026-hw10` | **`kind load docker-image`** |
| **Q6** | **Container Port (`deployment.yaml`)** | `containerPort: 9696` | **`9696`** |
| **Q7** | **Service Selector (`service.yaml`)** | `selector: app: subscription` | **`app: subscription`** |
| **Q8** | **HPA `maxReplicas` (`hpa.yaml`)** | `autoscaling/v2` `maxReplicas: 3` | **`3`** |




