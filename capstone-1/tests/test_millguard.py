"""Unit and FastAPI integration tests for MillGuard Capstone 1."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lambda_function import lambda_handler
from model import (
    FEATURE_NAMES,
    LEAKAGE_AND_ID_COLUMNS,
    TARGET_COLUMN,
    assess_maintenance_action,
    build_feature_frame,
    evaluate_threshold_economics,
    find_cost_optimal_threshold,
    load_raw_dataset,
    records_to_matrix,
)
from predict import app, runtime

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_leakage_columns_never_enter_feature_matrix() -> None:
    df = load_raw_dataset(ROOT_DIR / "data" / "ai4i2020.csv").head(25)
    feats = build_feature_frame(df)
    assert list(feats.columns) == list(FEATURE_NAMES)
    for forbidden in (*LEAKAGE_AND_ID_COLUMNS, TARGET_COLUMN):
        assert forbidden not in feats.columns
    assert not feats.isna().any().any()


def test_physics_feature_engineering_exact_formulas() -> None:
    rec = {
        "product_type": "L",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.0,
        "tool_wear_min": 200.0,
    }
    X, df = records_to_matrix([rec])
    assert X.shape == (1, len(FEATURE_NAMES))
    assert X.dtype == np.float32
    assert math.isclose(df.loc[0, "temp_diff_k"], 10.0, rel_tol=1e-6)
    expected_power = 40.0 * (2.0 * math.pi * 1500.0 / 60.0)
    assert math.isclose(df.loc[0, "mechanical_power_w"], expected_power, rel_tol=1e-6)
    assert math.isclose(df.loc[0, "overstrain_nm_min"], 8000.0, rel_tol=1e-6)
    assert df.loc[0, "type_L"] == 1.0 and df.loc[0, "type_M"] == 0.0 and df.loc[0, "type_H"] == 0.0


def test_cost_optimal_threshold_prefers_catching_failures() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.02, 0.05, 0.08, 0.12, 0.15, 0.22, 0.30, 0.40, 0.65, 0.85])
    best = find_cost_optimal_threshold(y_true, y_prob)
    assert best["recall"] == 1.0
    assert best["net_savings_usd"] > 0
    econ = evaluate_threshold_economics(y_true, y_prob, best["threshold"])
    assert econ["ml_total_cost_usd"] < econ["reactive_baseline_cost_usd"]


def test_assess_maintenance_action_tiers_and_drivers() -> None:
    risky = {
        "product_type": "L",
        "air_temp_k": 303.5,
        "process_temp_k": 311.2,
        "rotational_speed_rpm": 1280.0,
        "torque_nm": 64.0,
        "tool_wear_min": 215.0,
    }
    res = assess_maintenance_action(0.92, 0.30, risky)
    assert res["risk_tier"] == "immediate_halt"
    assert res["will_fail"] is True
    assert any("Heat dissipation" in d for d in res["likely_physical_drivers"])
    assert any("Overstrain" in d for d in res["likely_physical_drivers"])


def test_fastapi_endpoints_and_onnx_pickle_parity() -> None:
    with TestClient(app) as client:
        # UI index
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "MillGuard" in r_idx.text

        # Health & model-info
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["inference_engine"] == "onnxruntime"
        assert h["onnx_sha256"]

        r_info = client.get("/model-info")
        assert r_info.status_code == 200
        assert len(r_info.json()["metrics"]["leaderboard_validation"]) == 5

        healthy = {
            "product_type": "M",
            "air_temp_k": 298.8,
            "process_temp_k": 309.5,
            "rotational_speed_rpm": 1550.0,
            "torque_nm": 40.0,
            "tool_wear_min": 45.0,
        }
        risky = {
            "product_type": "L",
            "air_temp_k": 303.4,
            "process_temp_k": 311.2,
            "rotational_speed_rpm": 1290.0,
            "torque_nm": 63.0,
            "tool_wear_min": 218.0,
        }
        r_healthy = client.post("/predict", json=healthy)
        r_risky_onnx = client.post("/predict?engine=onnx", json=risky)
        r_risky_pkl = client.post("/predict?engine=pickle", json=risky)
        assert r_healthy.status_code == 200
        assert r_risky_onnx.status_code == 200
        assert r_risky_pkl.status_code == 200

        p_h = r_healthy.json()["failure_probability"]
        p_o = r_risky_onnx.json()["failure_probability"]
        p_p = r_risky_pkl.json()["failure_probability"]
        assert p_o > p_h
        assert abs(p_o - p_p) < 1e-3
        assert r_risky_onnx.json()["will_fail"] is True

        # Batch endpoint
        r_batch = client.post("/predict/batch", json={"cycles": [healthy, risky]})
        assert r_batch.status_code == 200
        b = r_batch.json()
        assert b["cycle_count"] == 2
        assert b["flagged_for_maintenance"] >= 1

        # Physical thermal validation rejects process_temp_k < air_temp_k
        bad = {**healthy, "air_temp_k": 315.0, "process_temp_k": 300.0}
        r_bad = client.post("/predict", json=bad)
        assert r_bad.status_code == 422


def test_serverless_lambda_handler() -> None:
    payload = {
        "product_type": "L",
        "air_temp_k": 303.4,
        "process_temp_k": 311.2,
        "rotational_speed_rpm": 1290.0,
        "torque_nm": 63.0,
        "tool_wear_min": 218.0,
    }
    direct = lambda_handler(payload, None)
    assert direct["inference_engine"] == "onnxruntime-lambda"
    assert direct["will_fail"] is True

    apigw = lambda_handler({"body": json.dumps(payload)}, None)
    assert apigw["statusCode"] == 200
    parsed = json.loads(apigw["body"])
    assert math.isclose(parsed["failure_probability"], direct["failure_probability"], rel_tol=1e-6)
