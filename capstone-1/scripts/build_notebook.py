#!/usr/bin/env python3
"""Build and save the reproducible EDA + Modeling notebook (notebook.ipynb) for MillGuard."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


def build() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# MillGuard: Industrial CNC Predictive Maintenance & Risk-Optimal Dispatch

**DataTalks.Club Machine Learning Zoomcamp 2026 — Capstone Project 1**

This notebook walks end-to-end through:
1. **Problem Framing & Economic Model** ($180 preventive maintenance vs. $4,500 unplanned spindle failure)
2. **Data Ingestion, Cleaning & Strict Target-Leakage Audits** (`UCI #601 AI4I 2020`, 10,000 cycles)
3. **Extensive Exploratory Data Analysis (EDA)** — class imbalance, failure-mode anatomy, physical failure boundaries, correlations, and Mutual Information
4. **Physics-Informed Feature Engineering** (thermodynamic ΔT, mechanical power, overstrain index)
5. **5-Family Model Selection & Hyperparameter Tuning** (`LogisticRegression`, `RandomForest`, `MLPClassifier` Neural Network, `LightGBM`, `XGBoost`)
6. **5-Fold Stratified Cross-Validation, Cost-Optimal Thresholding, Held-Out Test Evaluation & ONNX Parity**
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score

from model import (
    FAILURE_MODE_COLUMNS,
    FEATURE_NAMES,
    LEAKAGE_AND_ID_COLUMNS,
    OVERSTRAIN_LIMIT_BY_TYPE,
    PREVENTIVE_INSPECTION_COST_USD,
    TARGET_COLUMN,
    UNPLANNED_BREAKDOWN_COST_USD,
    build_feature_frame,
    evaluate_threshold_economics,
    load_raw_dataset,
)
from train import (
    build_estimator,
    run_5fold_cv,
    split_stratified_60_20_20,
    tune_all_families,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid")

ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
IMG_DIR = ROOT / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

df = load_raw_dataset(DATA_PATH)
print(f"Dataset shape: {df.shape}")
df.head()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data Integrity, Ranges & Strict Leakage Audit

Before touching any model, we check for missing values, duplicate IDs, UTF-8 BOM artifacts, sensor physical bounds, and **target-leakage columns**.
Notice that `ai4i2020.csv` ships with five post-hoc failure diagnosis columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) plus row identifiers (`UDI`, `Product ID`). Including any failure-mode column as a feature would leak the target; `model.py` enforces their unconditional removal.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print("Missing values per column:")
print(df.isna().sum().to_string())
print(f"\\nUnique UDI: {df['UDI'].nunique():,} | Unique Product ID: {df['Product ID'].nunique():,}")
print(f"Target positive rate: {df[TARGET_COLUMN].mean():.4%} ({df[TARGET_COLUMN].sum()} failures / {len(df):,} cycles)")

sensor_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
display(df[sensor_cols].describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]].round(3))

# Failure mode anatomy & real-data anomalies
modes = list(FAILURE_MODE_COLUMNS)
mode_counts = df[modes].sum().sort_values(ascending=False)
unattributed = int(((df[TARGET_COLUMN] == 1) & (df[modes].sum(axis=1) == 0)).sum())
rnf_non_fail = int(((df["RNF"] == 1) & (df[TARGET_COLUMN] == 0)).sum())
multi_mode = int(((df[TARGET_COLUMN] == 1) & (df[modes].sum(axis=1) >= 2)).sum())
print("\\nFailure Mode Counts:")
print(mode_counts.to_string())
print(f"\\nAnomalies discovered:")
print(f"  - Failures with all 5 sub-mode flags == 0 (unattributed): {unattributed}")
print(f"  - Random Failure flag (RNF==1) where Machine failure == 0: {rnf_non_fail} / {int(df['RNF'].sum())}")
print(f"  - Compound multi-mode failures (>=2 simultaneous mechanisms): {multi_mode}")

# Risk stratification by Product Quality Tier
tier_stats = df.groupby("Type")[TARGET_COLUMN].agg(["count", "sum", "mean"]).rename(
    columns={"count": "cycles", "sum": "failures", "mean": "failure_rate"}
)
tier_stats["failure_rate_pct"] = (100 * tier_stats["failure_rate"]).round(2)
display(tier_stats)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Physics-Informed Feature Engineering & Thermodynamic Boundary EDA

CNC milling failures obey physical laws:
- **Heat Dissipation Failure (HDF):** Occurs when thermal differential $\\Delta T = T_{\\text{process}} - T_{\\text{air}} < 8.6\\text{ K}$ while spindle speed $< 1{,}380\\text{ rpm}$.
- **Power Failure (PWF):** Mechanical cutting power $P = \\tau \\cdot \\omega = \\tau \\cdot \\frac{2\\pi \\cdot \\text{rpm}}{60}$ falls outside $[3{,}500\\text{ W},\\, 9{,}000\\text{ W}]$.
- **Overstrain Failure (OSF):** Product $\\text{ToolWear} \\times \\text{Torque}$ exceeds quality-tier structural thresholds (`L`: 11,000, `M`: 12,000, `H`: 13,000 min·Nm).
- **Tool Wear Failure (TWF):** Cumulative tool wear reaches 200–240 min.

Let's construct the leak-free 16-feature physics representation via `build_feature_frame(df)` and visualize the empirical failure envelopes.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """X_df = build_feature_frame(df)
y = df[TARGET_COLUMN].to_numpy(dtype=int)
assert set(LEAKAGE_AND_ID_COLUMNS).isdisjoint(X_df.columns), "Leakage column detected!"
print(f"Engineered leak-free feature matrix: {X_df.shape} -> {list(X_df.columns)}")

plot_df = X_df.copy()
plot_df["failure"] = y
plot_df["Type"] = df["Type"]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=140)
fig.patch.set_facecolor("#0f172a")
for ax in axes.flat:
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for s in ax.spines.values():
        s.set_color("#334155")

healthy_mask = plot_df["failure"] == 0
fail_mask = plot_df["failure"] == 1

# 1. Thermal Differential vs Rotational Speed (HDF Envelope)
ax = axes[0, 0]
ax.scatter(plot_df.loc[healthy_mask, "rotational_speed_rpm"], plot_df.loc[healthy_mask, "temp_diff_k"], s=8, alpha=0.22, color="#38bdf8", label="Healthy (0)")
ax.scatter(plot_df.loc[fail_mask, "rotational_speed_rpm"], plot_df.loc[fail_mask, "temp_diff_k"], s=20, alpha=0.85, color="#fb7185", label="Failure (1)")
ax.axhline(8.6, color="#f59e0b", ls="--", lw=1.4, label="ΔT = 8.6 K boundary")
ax.axvline(1380, color="#34d399", ls="--", lw=1.4, label="1,380 rpm boundary")
ax.set_title("Heat Dissipation Failure Envelope (ΔT vs Rotational Speed)")
ax.set_xlabel("Rotational Speed [rpm]")
ax.set_ylabel("Process − Air Temperature ΔT [K]")
ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

# 2. Mechanical Power Distribution (PWF Envelope)
ax = axes[0, 1]
ax.hist(plot_df.loc[healthy_mask, "mechanical_power_w"], bins=45, alpha=0.55, color="#38bdf8", density=True, label="Healthy (0)")
ax.hist(plot_df.loc[fail_mask, "mechanical_power_w"], bins=45, alpha=0.75, color="#fb7185", density=True, label="Failure (1)")
ax.axvline(3500, color="#f59e0b", ls="--", lw=1.5, label="3,500 W / 9,000 W bounds")
ax.axvline(9000, color="#f59e0b", ls="--", lw=1.5)
ax.set_title("Mechanical Power Density: Healthy vs Failure Cycles")
ax.set_xlabel("Mechanical Power P = τ·ω [W]")
ax.set_ylabel("Density")
ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

# 3. Tool Wear x Torque Overstrain (OSF Envelope)
ax = axes[1, 0]
ax.scatter(plot_df.loc[healthy_mask, "tool_wear_min"], plot_df.loc[healthy_mask, "overstrain_nm_min"], s=8, alpha=0.22, color="#38bdf8", label="Healthy (0)")
ax.scatter(plot_df.loc[fail_mask, "tool_wear_min"], plot_df.loc[fail_mask, "overstrain_nm_min"], s=20, alpha=0.85, color="#fb7185", label="Failure (1)")
ax.axhline(11000, color="#f59e0b", ls="--", lw=1.4, label="Tier-L Overstrain (11,000 min·Nm)")
ax.axvline(200, color="#c084fc", ls="--", lw=1.4, label="Wear-out onset (200 min)")
ax.set_title("Overstrain & Tool Wear Failure Boundary")
ax.set_xlabel("Tool Wear [min]")
ax.set_ylabel("Overstrain (Wear × Torque) [min·Nm]")
ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

# 4. Failure Mode Breakdown
ax = axes[1, 1]
mode_bar = df[list(FAILURE_MODE_COLUMNS)].sum().sort_values(ascending=True)
bars = ax.barh(mode_bar.index, mode_bar.values, color=["#64748b", "#c084fc", "#38bdf8", "#f59e0b", "#fb7185"])
for b in bars:
    ax.text(b.get_width() + 2, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", color="#f8fafc", fontweight="bold")
ax.set_title("Physical Failure Mode Frequency (EDA Diagnosis Only — Excluded from Features)")
ax.set_xlabel("Cycle Count")
ax.set_xlim(0, mode_bar.max() * 1.18)

plt.tight_layout(pad=2.0)
fig.savefig(IMG_DIR / "eda_physics_boundaries.png", facecolor=fig.get_facecolor())
plt.close(fig)
from IPython.display import Image, display
display(Image(filename=str(IMG_DIR / "eda_physics_boundaries.png")))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Feature Correlations & Non-Linear Mutual Information Analysis

Because failure envelopes are strongly non-linear (e.g., power fails at *both* very low and very high values; heat dissipation requires the interaction of low ΔT and low RPM), linear Pearson correlation underestimates predictive signal. Comparing Pearson $|r|$ against **Mutual Information (MI)** confirms that physics-engineered features (`mechanical_power_w`, `power_deviation_w`, `overstrain_nm_min`, `temp_diff_k`, `torque_to_speed_ratio`) dominate predictive signal.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """mi_vals = mutual_info_classif(X_df.to_numpy(dtype=np.float64), y, random_state=42)
mi_series = pd.Series(mi_vals, index=X_df.columns).sort_values(ascending=True)
corr_target = X_df.corrwith(pd.Series(y, index=X_df.index)).abs().sort_values(ascending=False)

summary_fi = pd.DataFrame({
    "mutual_information": mi_series.reindex(X_df.columns).round(5),
    "abs_pearson_r": corr_target.reindex(X_df.columns).round(4),
}).sort_values("mutual_information", ascending=False)
display(summary_fi)

fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=140)
fig.patch.set_facecolor("#0f172a")
for ax in axes:
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")

# Left: Mutual Information horizontal bar chart
ax = axes[0]
top_mi = mi_series.tail(12)
colors = ["#34d399" if c in ("mechanical_power_w", "power_deviation_w", "overstrain_nm_min", "temp_diff_k", "torque_to_speed_ratio", "wear_to_speed_ratio", "temp_ratio") else "#38bdf8" for c in top_mi.index]
ax.barh(top_mi.index, top_mi.values, color=colors)
ax.set_title("Top 12 Features by Mutual Information (Green = Physics Engineered)")
ax.set_xlabel("Mutual Information (nats)")
ax.grid(True, axis="x", alpha=0.2, color="#64748b")

# Right: Correlation matrix of core raw + engineered features
ax = axes[1]
core_cols = [
    "air_temp_k", "process_temp_k", "temp_diff_k",
    "rotational_speed_rpm", "torque_nm", "mechanical_power_w",
    "tool_wear_min", "overstrain_nm_min", "power_deviation_w",
]
corr_mat = X_df[core_cols].corr()
sns.heatmap(corr_mat, ax=ax, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7.5}, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix (Core Sensors & Physics Terms)")
plt.setp(ax.get_xticklabels(), rotation=40, ha="right", color="#cbd5e1", fontsize=8)
plt.setp(ax.get_yticklabels(), color="#cbd5e1", fontsize=8)

plt.tight_layout(pad=2.0)
fig.savefig(IMG_DIR / "eda_correlations_mi.png", facecolor=fig.get_facecolor())
plt.close(fig)
display(Image(filename=str(IMG_DIR / "eda_correlations_mi.png")))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Multi-Family Model Selection, Hyperparameter Tuning & Neural Architecture Comparison

Using a deterministic stratified **60% Train (`6,000`) / 20% Validation (`2,000`) / 20% Test (`2,000`)** split (`random_state=42`), we train and tune **5 distinct model families**:
1. **Logistic Regression** (L2 linear baseline, `class_weight="balanced"`, tuned `C`)
2. **Random Forest** (bagged trees, tuned `max_depth`, `min_samples_leaf`, `n_estimators`)
3. **MLP Neural Network** (`StandardScaler` + `MLPClassifier`, explicitly tuning architecture depth `[64]`, `[128, 64]`, `[128, 64, 32]`, L2 `alpha`, and `learning_rate_init` with early stopping)
4. **LightGBM** (leaf-wise gradient boosting, tuned `num_leaves`, `learning_rate`, `scale_pos_weight`)
5. **XGBoost** (depth-wise gradient boosting, tuned `max_depth`, `min_child_weight`, `scale_pos_weight`)

Because only `3.39%` of cycles fail, we rank models primarily by **Validation PR-AUC (Average Precision)** alongside **ROC-AUC** and **Cost-Optimal Expected Maintenance Savings**.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """X = X_df.to_numpy(dtype=np.float32)
X_train, X_val, X_test, y_train, y_val, y_test = split_stratified_60_20_20(X, y)
X_full_train = np.vstack([X_train, X_val])
y_full_train = np.concatenate([y_train, y_val])

print(f"Train={len(y_train)} (pos={y_train.sum()}) | Val={len(y_val)} (pos={y_val.sum()}) | Test={len(y_test)} (pos={y_test.sum()})")
leaderboard, val_probas = tune_all_families(X_train, y_train, X_val, y_val)

lb_df = pd.DataFrame(leaderboard)[
    ["family", "val_pr_auc", "val_roc_auc", "val_f1", "val_recall", "val_precision", "val_threshold", "val_cost_savings_pct"]
]
display(lb_df)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. 5-Fold Stratified Cross-Validation, Held-Out Test Evaluation & ONNX Parity Check

We validate the winning family via 5-fold Stratified CV on `full_train` (8,000 cycles), determine the out-of-fold cost-optimal decision threshold, refit on `full_train`, evaluate once on the untouched held-out `test` split (2,000 cycles), and inspect the exported `artifacts/metrics.json` & ONNX verification receipt produced by `train.py`.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """champ = leaderboard[0]
cv_res = run_5fold_cv(champ["family"], champ["params"], X_full_train, y_full_train)
print("5-Fold Stratified CV Summary:")
print(json.dumps(cv_res, indent=2))

pos_w_full = float(np.sum(y_full_train == 0) / max(1, np.sum(y_full_train == 1)))
final_model = build_estimator(champ["family"], champ["params"], pos_w_full)
final_model.fit(X_full_train, y_full_train)
test_prob = final_model.predict_proba(X_test)[:, 1]

test_summary = {
    "champion_family": champ["family"],
    "test_pr_auc": round(float(average_precision_score(y_test, test_prob)), 5),
    "test_roc_auc": round(float(roc_auc_score(y_test, test_prob)), 5),
    **evaluate_threshold_economics(y_test, test_prob, cv_res["oof_optimal_threshold"]),
}
print("\\nHeld-Out Test Evaluation:")
print(json.dumps(test_summary, indent=2))

metrics_file = ROOT / "artifacts" / "metrics.json"
if metrics_file.exists():
    exported = json.loads(metrics_file.read_text(encoding="utf-8"))
    print("\\nExported Production Artifact & ONNX Parity Receipt:")
    print(json.dumps({
        "model_bin_sha256": exported["model_bin_sha256"],
        "onnx": exported["onnx"],
        "top_5_features": list(exported.get("feature_importances", {}).items())[:5],
    }, indent=2))
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    out_path = ROOT / "notebook.ipynb"
    nbf.write(nb, out_path)
    print(f"Wrote notebook template to {out_path} ({len(cells)} cells)")
    return out_path


if __name__ == "__main__":
    build()
