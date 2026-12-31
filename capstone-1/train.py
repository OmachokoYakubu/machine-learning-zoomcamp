#!/usr/bin/env python3
"""Train, tune, compare 5 model families (including MLP Neural Network), export
checksummed pickle + ONNX artifacts, and generate diagnostic plots for MillGuard.
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import onnxruntime as ort
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model import (
    FEATURE_NAMES,
    PREVENTIVE_INSPECTION_COST_USD,
    TARGET_COLUMN,
    UNPLANNED_BREAKDOWN_COST_USD,
    build_feature_frame,
    evaluate_threshold_economics,
    find_cost_optimal_threshold,
    load_raw_dataset,
    sha256_file,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT_DIR / "data" / "ai4i2020.csv"
DEFAULT_ARTIFACTS = ROOT_DIR / "artifacts"
DEFAULT_IMAGES = ROOT_DIR / "docs" / "images"
RANDOM_SEED = 42


def split_stratified_60_20_20(
    X: np.ndarray, y: np.ndarray, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified 60% train / 20% validation / 20% held-out test split."""
    X_full_train, X_test, y_full_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train, y_full_train, test_size=0.25, random_state=seed, stratify=y_full_train
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _score_val(y_val: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    pr_auc = float(average_precision_score(y_val, y_prob))
    roc_auc = float(roc_auc_score(y_val, y_prob))
    econ = find_cost_optimal_threshold(y_val, y_prob)
    return {
        "val_pr_auc": round(pr_auc, 5),
        "val_roc_auc": round(roc_auc, 5),
        "val_f1": econ["f1"],
        "val_precision": econ["precision"],
        "val_recall": econ["recall"],
        "val_threshold": econ["threshold"],
        "val_cost_savings_pct": econ["net_savings_pct"],
        "val_cost_usd": econ["ml_total_cost_usd"],
    }


def build_estimator(family: str, params: dict[str, Any], pos_weight: float) -> Any:
    """Instantiate a reproducible estimator for the given family and hyperparameters."""
    if family == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=params["C"],
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
    if family == "mlp_neural_net":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
                        alpha=params["alpha"],
                        learning_rate_init=params["learning_rate_init"],
                        batch_size=128,
                        max_iter=120,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=10,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if family == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            subsample_freq=1,
            colsample_bytree=params["colsample_bytree"],
            scale_pos_weight=params.get("scale_pos_weight", pos_weight),
            force_col_wise=True,
            random_state=RANDOM_SEED,
            n_jobs=2,
            verbose=-1,
        )
    if family == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            scale_pos_weight=params.get("scale_pos_weight", pos_weight),
            eval_metric="aucpr",
            tree_method="hist",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
    raise ValueError(f"Unknown model family: {family}")


def tune_all_families(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Train and tune 5 distinct model families (linear, tree, neural net, GBDTs)."""
    pos_weight = float(np.sum(y_train == 0) / max(1, np.sum(y_train == 1)))

    search_spaces: dict[str, list[dict[str, Any]]] = {
        "logistic_regression": [
            {"C": 0.05},
            {"C": 0.25},
            {"C": 1.0},
            {"C": 5.0},
        ],
        "random_forest": [
            {"n_estimators": 140, "max_depth": 10, "min_samples_leaf": 2},
            {"n_estimators": 160, "max_depth": 14, "min_samples_leaf": 1},
            {"n_estimators": 180, "max_depth": None, "min_samples_leaf": 1},
        ],
        "mlp_neural_net": [
            {"hidden_layer_sizes": [64], "alpha": 1e-4, "learning_rate_init": 3e-3},
            {"hidden_layer_sizes": [96, 48], "alpha": 1e-3, "learning_rate_init": 3e-3},
            {"hidden_layer_sizes": [96, 48, 24], "alpha": 1e-2, "learning_rate_init": 2e-3},
        ],
        "lightgbm": [
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 15,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "scale_pos_weight": 5.0,
            },
            {
                "n_estimators": 250,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 10,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "scale_pos_weight": 4.0,
            },
            {
                "n_estimators": 220,
                "learning_rate": 0.05,
                "num_leaves": 20,
                "min_child_samples": 12,
                "subsample": 0.90,
                "colsample_bytree": 0.90,
                "scale_pos_weight": 1.0,
            },
        ],
        "xgboost": [
            {
                "n_estimators": 220,
                "learning_rate": 0.05,
                "max_depth": 4,
                "min_child_weight": 2,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "scale_pos_weight": 5.0,
            },
            {
                "n_estimators": 260,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_child_weight": 1,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "scale_pos_weight": 4.0,
            },
            {
                "n_estimators": 260,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_child_weight": 1,
                "subsample": 0.90,
                "colsample_bytree": 0.90,
                "scale_pos_weight": 1.0,
            },
        ],
    }

    leaderboard: list[dict[str, Any]] = []
    val_probas: dict[str, np.ndarray] = {}

    for family, grid in search_spaces.items():
        best_row: dict[str, Any] | None = None
        best_prob: np.ndarray | None = None
        for params in grid:
            est = build_estimator(family, params, pos_weight)
            est.fit(X_train, y_train)
            prob = est.predict_proba(X_val)[:, 1]
            scores = _score_val(y_val, prob)
            row = {"family": family, "params": params, **scores}
            if best_row is None or row["val_pr_auc"] > best_row["val_pr_auc"]:
                best_row = row
                best_prob = prob
        assert best_row is not None and best_prob is not None
        leaderboard.append(best_row)
        val_probas[family] = best_prob
        print(
            f"  [{family:19s}] Val PR-AUC={best_row['val_pr_auc']:.4f} | "
            f"ROC-AUC={best_row['val_roc_auc']:.4f} | F1={best_row['val_f1']:.4f} | "
            f"Cost Savings={best_row['val_cost_savings_pct']:.1f}% | params={best_row['params']}"
        )

    leaderboard.sort(key=lambda r: (r["val_pr_auc"], r["val_roc_auc"]), reverse=True)
    return leaderboard, val_probas


def run_5fold_cv(
    family: str,
    params: dict[str, Any],
    X_full_train: np.ndarray,
    y_full_train: np.ndarray,
) -> dict[str, Any]:
    """Run 5-fold stratified CV on full_train (80%) to verify generalization stability."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    oof_probs = np.zeros(len(y_full_train), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X_full_train, y_full_train):
        X_tr, y_tr = X_full_train[tr_idx], y_full_train[tr_idx]
        X_va, y_va = X_full_train[va_idx], y_full_train[va_idx]
        pos_w = float(np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1)))
        est = build_estimator(family, params, pos_w)
        est.fit(X_tr, y_tr)
        prob = est.predict_proba(X_va)[:, 1]
        oof_probs[va_idx] = prob
        pr_scores.append(float(average_precision_score(y_va, prob)))
        roc_scores.append(float(roc_auc_score(y_va, prob)))

    oof_econ = find_cost_optimal_threshold(y_full_train, oof_probs)
    return {
        "folds": 5,
        "pr_auc_mean": round(float(np.mean(pr_scores)), 5),
        "pr_auc_std": round(float(np.std(pr_scores)), 5),
        "roc_auc_mean": round(float(np.mean(roc_scores)), 5),
        "roc_auc_std": round(float(np.std(roc_scores)), 5),
        "oof_optimal_threshold": oof_econ["threshold"],
        "oof_f1": oof_econ["f1"],
        "oof_cost_savings_pct": oof_econ["net_savings_pct"],
    }


def export_champion_to_onnx(
    family: str,
    model: Any,
    X_sample: np.ndarray,
    onnx_path: Path,
) -> dict[str, Any]:
    """Export champion model to ONNX and verify numerical parity under onnxruntime."""
    from skl2onnx.common.data_types import FloatTensorType

    initial_types = [("float_input", FloatTensorType([None, X_sample.shape[1]]))]
    if family == "xgboost":
        from onnxmltools.convert import convert_xgboost

        onnx_model = convert_xgboost(model, initial_types=initial_types, target_opset=15)
    elif family == "lightgbm":
        from onnxmltools.convert import convert_lightgbm

        onnx_model = convert_lightgbm(
            model, initial_types=initial_types, target_opset=15, zipmap=False
        )
    else:
        from skl2onnx import convert_sklearn

        onnx_model = convert_sklearn(
            model, initial_types=initial_types, options={id(model): {"zipmap": False}}
        )

    onnx_path.write_bytes(onnx_model.SerializeToString())

    # Verify exact probability parity against native predict_proba
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X_sample.astype(np.float32)})
    raw_probs = outputs[1]
    if isinstance(raw_probs, list):
        onnx_pos = np.array([float(d[1]) for d in raw_probs], dtype=np.float64)
    else:
        onnx_pos = np.asarray(raw_probs, dtype=np.float64)[:, 1]

    native_pos = model.predict_proba(X_sample)[:, 1].astype(np.float64)
    max_abs_diff = float(np.max(np.abs(native_pos - onnx_pos)))
    if max_abs_diff > 1e-3:
        raise RuntimeError(
            f"ONNX parity check failed for {family}: max_abs_diff={max_abs_diff:.6f}"
        )

    return {
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "max_abs_prob_diff": round(max_abs_diff, 8),
        "input_name": input_name,
    }


def save_diagnostic_plots(
    leaderboard: list[dict[str, Any]],
    val_probas: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    test_threshold: float,
    champion_family: str,
    out_path: Path,
) -> None:
    """Save a 2x2 diagnostic dashboard: PR curves, ROC curves, Cost Curve, Test Confusion Matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    colors = ["#38bdf8", "#34d399", "#f59e0b", "#c084fc", "#fb7185"]

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # 1. Precision-Recall Curves (Validation)
    ax = axes[0, 0]
    for idx, row in enumerate(leaderboard):
        fam = row["family"]
        p, r, _ = precision_recall_curve(y_val, val_probas[fam])
        ax.plot(r, p, lw=2.1, color=colors[idx % len(colors)], label=f"{fam} (PR-AUC={row['val_pr_auc']:.4f})")
    ax.set_title("Validation Precision-Recall Curves (5 Model Families)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.2, color="#64748b")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="lower left")

    # 2. ROC Curves (Validation)
    ax = axes[0, 1]
    for idx, row in enumerate(leaderboard):
        fam = row["family"]
        fpr, tpr, _ = roc_curve(y_val, val_probas[fam])
        ax.plot(fpr, tpr, lw=2.1, color=colors[idx % len(colors)], label=f"{fam} (ROC-AUC={row['val_roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2)
    ax.set_title("Validation ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, alpha=0.2, color="#64748b")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="lower right")

    # 3. Expected Maintenance Cost vs Decision Threshold (Held-Out Test)
    ax = axes[1, 0]
    thrs = np.linspace(0.05, 0.90, 86)
    costs = [evaluate_threshold_economics(y_test, test_prob, float(t))["ml_total_cost_usd"] for t in thrs]
    baseline = float(np.sum(y_test == 1) * UNPLANNED_BREAKDOWN_COST_USD)
    chosen_cost = evaluate_threshold_economics(y_test, test_prob, test_threshold)["ml_total_cost_usd"]
    ax.plot(thrs, [c / 1000.0 for c in costs], color="#38bdf8", lw=2.2, label="MillGuard Total Cost")
    ax.axhline(baseline / 1000.0, color="#fb7185", ls="--", lw=1.6, label=f"No-ML Reactive Baseline (${baseline/1000:.1f}k)")
    ax.axvline(test_threshold, color="#34d399", ls=":", lw=1.8, label=f"Selected Threshold ({test_threshold:.2f} → ${chosen_cost/1000:.1f}k)")
    ax.set_title(f"Held-Out Test Economics ({champion_family}, ${PREVENTIVE_INSPECTION_COST_USD:.0f} vs ${UNPLANNED_BREAKDOWN_COST_USD:.0f})")
    ax.set_xlabel("Failure Probability Decision Threshold")
    ax.set_ylabel("Total Test-Window Cost ($ Thousands)")
    ax.grid(True, alpha=0.2, color="#64748b")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    # 4. Held-Out Test Confusion Matrix
    ax = axes[1, 1]
    cm = confusion_matrix(y_test, (test_prob >= test_threshold).astype(int))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred Healthy", "Pred Failure"])
    ax.set_yticks([0, 1], labels=["Actual Healthy", "Actual Failure"])
    ax.set_title(f"Held-Out Test Confusion Matrix (n={len(y_test)}, thr={test_threshold:.2f})")
    thresh_val = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="#0f172a" if cm[i, j] > thresh_val else "#f8fafc",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(pad=2.0)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_pipeline(
    data_path: Path = DEFAULT_DATA,
    artifacts_dir: Path = DEFAULT_ARTIFACTS,
    images_dir: Path = DEFAULT_IMAGES,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset(data_path)
    X_df = build_feature_frame(df)
    X = X_df.to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, X_val, X_test, y_train, y_val, y_test = split_stratified_60_20_20(X, y)
    X_full_train = np.vstack([X_train, X_val])
    y_full_train = np.concatenate([y_train, y_val])

    print(
        f"Loaded {len(df):,} cycles ({y.sum()} failures = {100*y.mean():.2f}%). "
        f"Split: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}."
    )
    print("Tuning 5 model families (LogisticRegression, RandomForest, MLP Neural Net, LightGBM, XGBoost)...")
    leaderboard, val_probas = tune_all_families(X_train, y_train, X_val, y_val)

    champion = leaderboard[0]
    champ_family = champion["family"]
    champ_params = champion["params"]
    print(f"\nChampion family: {champ_family} (Val PR-AUC={champion['val_pr_auc']:.5f})")

    print("Running 5-fold Stratified CV on full_train (8,000 cycles)...")
    cv_summary = run_5fold_cv(champ_family, champ_params, X_full_train, y_full_train)
    decision_threshold = float(cv_summary["oof_optimal_threshold"])
    print(
        f"5-Fold CV: PR-AUC={cv_summary['pr_auc_mean']:.4f} ± {cv_summary['pr_auc_std']:.4f} | "
        f"ROC-AUC={cv_summary['roc_auc_mean']:.4f} ± {cv_summary['roc_auc_std']:.4f} | "
        f"OOF Cost-Optimal Threshold={decision_threshold:.2f}"
    )

    # Retrain champion on full_train (80%) and evaluate once on untouched held-out test (20%)
    pos_w_full = float(np.sum(y_full_train == 0) / max(1, np.sum(y_full_train == 1)))
    final_model = build_estimator(champ_family, champ_params, pos_w_full)
    final_model.fit(X_full_train, y_full_train)

    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_prob))
    test_roc_auc = float(roc_auc_score(y_test, test_prob))
    test_econ = evaluate_threshold_economics(y_test, test_prob, decision_threshold)
    print(
        f"Held-Out Test (n={len(y_test)}): PR-AUC={test_pr_auc:.5f} | ROC-AUC={test_roc_auc:.5f} | "
        f"F1={test_econ['f1']:.4f} | Recall={test_econ['recall']:.4f} | Precision={test_econ['precision']:.4f} | "
        f"Cost Savings={test_econ['net_savings_pct']:.1f}% (${test_econ['net_savings_usd']:,.0f})"
    )

    # Export pickle bundle
    model_bin_path = artifacts_dir / "model.bin"
    bundle = {
        "model": final_model,
        "champion_family": champ_family,
        "champion_params": champ_params,
        "feature_names": list(FEATURE_NAMES),
        "decision_threshold": decision_threshold,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with model_bin_path.open("wb") as f:
        pickle.dump(bundle, f)
    model_sha = sha256_file(model_bin_path)

    # Export ONNX + verify exact parity on held-out test set
    onnx_path = artifacts_dir / "model.onnx"
    onnx_info = export_champion_to_onnx(champ_family, final_model, X_test[:256], onnx_path)
    print(
        f"Exported ONNX artifact: {onnx_path.name} ({onnx_info['onnx_size_bytes']:,} bytes, "
        f"max_abs_diff={onnx_info['max_abs_prob_diff']:.2e})"
    )

    # Save diagnostic visualization
    plot_path = images_dir / "model_comparison_diagnostics.png"
    save_diagnostic_plots(
        leaderboard, val_probas, y_val, y_test, test_prob, decision_threshold, champ_family, plot_path
    )

    # Feature importances (if tree-based champion)
    feature_importances: dict[str, float] = {}
    if hasattr(final_model, "feature_importances_"):
        raw_imp = np.asarray(final_model.feature_importances_, dtype=float)
        norm_imp = raw_imp / max(float(raw_imp.sum()), 1e-12)
        feature_importances = {
            name: round(float(val), 5)
            for name, val in sorted(zip(FEATURE_NAMES, norm_imp), key=lambda kv: kv[1], reverse=True)
        }

    metadata = {
        "project": "MillGuard — Industrial CNC Predictive Maintenance",
        "dataset": {
            "source": "UCI #601 AI4I 2020 Predictive Maintenance Dataset",
            "file": data_path.name,
            "sha256": sha256_file(data_path),
            "rows": int(len(df)),
            "positive_failures": int(y.sum()),
            "positive_rate": round(float(y.mean()), 5),
        },
        "feature_names": list(FEATURE_NAMES),
        "champion_family": champ_family,
        "champion_params": champ_params,
        "decision_threshold": decision_threshold,
        "model_bin_sha256": model_sha,
        "onnx": onnx_info,
        "leaderboard_validation": leaderboard,
        "cv_5fold_full_train": cv_summary,
        "held_out_test": {
            "pr_auc": round(test_pr_auc, 5),
            "roc_auc": round(test_roc_auc, 5),
            **test_econ,
        },
        "feature_importances": feature_importances,
        "trained_at_utc": bundle["trained_at_utc"],
    }
    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved artifacts to {artifacts_dir} (model.bin sha256={model_sha[:16]}...)")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export MillGuard models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    args = parser.parse_args()
    train_pipeline(args.data, args.artifacts_dir, args.images_dir)


if __name__ == "__main__":
    main()
