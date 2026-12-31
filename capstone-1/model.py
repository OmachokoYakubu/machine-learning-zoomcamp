"""Domain feature engineering, leakage guards, and operational dispatch logic for MillGuard."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")
LEAKAGE_AND_ID_COLUMNS = ("UDI", "Product ID", *FAILURE_MODE_COLUMNS)

RAW_TO_CLEAN_MAP = {
    "Type": "product_type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

VALID_PRODUCT_TYPES = ("L", "M", "H")
TYPE_ORDINAL_MAP = {"L": 0.0, "M": 1.0, "H": 2.0}
OVERSTRAIN_LIMIT_BY_TYPE = {"L": 11000.0, "M": 12000.0, "H": 13000.0}

# Economics of CNC shop-floor interventions (used for cost-sensitive threshold tuning)
PREVENTIVE_INSPECTION_COST_USD = 180.0
UNPLANNED_BREAKDOWN_COST_USD = 4500.0

FEATURE_NAMES: tuple[str, ...] = (
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "temp_ratio",
    "mechanical_power_w",
    "power_deviation_w",
    "overstrain_nm_min",
    "wear_to_speed_ratio",
    "torque_to_speed_ratio",
    "type_tier_ord",
    "type_L",
    "type_M",
    "type_H",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    """Load AI4I 2020 CSV cleanly, stripping any UTF-8 BOM from the header."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in (*RAW_TO_CLEAN_MAP.keys(), TARGET_COLUMN) if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def normalize_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either raw UCI column names or API snake_case names and strip leakage columns."""
    out = df.copy()
    # Drop target and strict leakage/identifier columns if present
    drop_cols = [c for c in (*LEAKAGE_AND_ID_COLUMNS, TARGET_COLUMN) if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    rename_map = {k: v for k, v in RAW_TO_CLEAN_MAP.items() if k in out.columns}
    if rename_map:
        out = out.rename(columns=rename_map)

    required = list(RAW_TO_CLEAN_MAP.values())
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Input frame missing required sensor columns: {missing}")

    out["product_type"] = out["product_type"].astype(str).str.strip().str.upper()
    invalid_types = set(out["product_type"].unique()) - set(VALID_PRODUCT_TYPES)
    if invalid_types:
        raise ValueError(f"Invalid product_type values: {sorted(invalid_types)} (expected L, M, or H)")

    for col in required[1:]:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)
    return out[required]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physics-informed CNC features from raw/normalized telemetry without target leakage."""
    base = normalize_input_frame(df)
    air_k = base["air_temp_k"].to_numpy(dtype=np.float64)
    proc_k = base["process_temp_k"].to_numpy(dtype=np.float64)
    rpm = base["rotational_speed_rpm"].to_numpy(dtype=np.float64)
    torque = base["torque_nm"].to_numpy(dtype=np.float64)
    wear = base["tool_wear_min"].to_numpy(dtype=np.float64)
    ptype = base["product_type"].to_numpy()

    safe_air = np.clip(air_k, 1.0, None)
    safe_rpm = np.clip(rpm, 1.0, None)

    temp_diff_k = proc_k - air_k
    temp_ratio = proc_k / safe_air
    angular_vel_rad_s = (2.0 * math.pi * rpm) / 60.0
    mechanical_power_w = torque * angular_vel_rad_s
    power_deviation_w = np.abs(mechanical_power_w - 6250.0)
    overstrain_nm_min = wear * torque
    wear_to_speed_ratio = wear / safe_rpm
    torque_to_speed_ratio = torque / safe_rpm

    type_tier_ord = np.array([TYPE_ORDINAL_MAP[t] for t in ptype], dtype=np.float64)
    type_l = (ptype == "L").astype(np.float64)
    type_m = (ptype == "M").astype(np.float64)
    type_h = (ptype == "H").astype(np.float64)

    feats = pd.DataFrame(
        {
            "air_temp_k": air_k,
            "process_temp_k": proc_k,
            "rotational_speed_rpm": rpm,
            "torque_nm": torque,
            "tool_wear_min": wear,
            "temp_diff_k": temp_diff_k,
            "temp_ratio": temp_ratio,
            "mechanical_power_w": mechanical_power_w,
            "power_deviation_w": power_deviation_w,
            "overstrain_nm_min": overstrain_nm_min,
            "wear_to_speed_ratio": wear_to_speed_ratio,
            "torque_to_speed_ratio": torque_to_speed_ratio,
            "type_tier_ord": type_tier_ord,
            "type_L": type_l,
            "type_M": type_m,
            "type_H": type_h,
        },
        index=df.index,
    )
    return feats[list(FEATURE_NAMES)]


def records_to_matrix(records: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, pd.DataFrame]:
    """Convert one or more telemetry dictionaries into a contiguous float32 feature matrix."""
    df = pd.DataFrame(list(records))
    feats = build_feature_frame(df)
    return feats.to_numpy(dtype=np.float32), feats


def compute_physics_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Compute human-readable physical operating margins for an individual CNC cycle."""
    feats = build_feature_frame(pd.DataFrame([record])).iloc[0]
    ptype = str(record["product_type"]).strip().upper()
    overstrain_limit = OVERSTRAIN_LIMIT_BY_TYPE.get(ptype, 12000.0)
    temp_diff = float(feats["temp_diff_k"])
    power_w = float(feats["mechanical_power_w"])
    overstrain = float(feats["overstrain_nm_min"])
    wear = float(feats["tool_wear_min"])
    rpm = float(feats["rotational_speed_rpm"])

    drivers: list[str] = []
    if temp_diff < 8.8 and rpm < 1400.0:
        drivers.append(
            f"Heat dissipation envelope risk (ΔT={temp_diff:.2f} K < 8.6 K threshold at {rpm:.0f} rpm)"
        )
    if power_w < 3600.0 or power_w > 8800.0:
        drivers.append(
            f"Mechanical power envelope violation ({power_w:.0f} W outside 3,500–9,000 W safe band)"
        )
    if overstrain >= overstrain_limit * 0.85:
        drivers.append(
            f"Overstrain pressure ({overstrain:.0f} vs {overstrain_limit:.0f} min·Nm limit for tier {ptype})"
        )
    if wear >= 195.0:
        drivers.append(f"High tool wear accumulation ({wear:.0f} min approaching 200–240 min wear-out zone)")
    if not drivers:
        drivers.append("Nominal physical envelope (no primary thermal, power, or overstrain breach)")

    return {
        "temp_diff_k": round(temp_diff, 3),
        "mechanical_power_w": round(power_w, 2),
        "overstrain_nm_min": round(overstrain, 2),
        "overstrain_limit_nm_min": overstrain_limit,
        "overstrain_utilization_pct": round(100.0 * overstrain / overstrain_limit, 1),
        "likely_physical_drivers": drivers,
    }


def assess_maintenance_action(
    probability: float,
    threshold: float,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Map predicted failure probability and sensor physics to a shop-floor dispatch action."""
    prob = float(np.clip(probability, 0.0, 1.0))
    thr = float(np.clip(threshold, 0.05, 0.95))
    critical_cut = max(0.65, min(0.90, thr + 0.28))
    watch_cut = max(0.08, 0.45 * thr)

    if prob >= critical_cut:
        tier = "immediate_halt"
        action = (
            "CRITICAL: Pause spindle after current cut, inspect coolant & spindle load, "
            "and replace worn tooling before resuming batch."
        )
    elif prob >= thr:
        tier = "replace_tool_soon"
        action = (
            "HIGH RISK: Schedule preventive tool change and thermal/torque check before "
            "the next job changeover (cost-optimal intervention triggered)."
        )
    elif prob >= watch_cut:
        tier = "schedule_inspection"
        action = (
            "ELEVATED WATCH: Keep spindle running under close telemetry monitoring; "
            "queue inspection during the next planned shift break."
        )
    else:
        tier = "normal_run"
        action = "NOMINAL: Continue normal CNC production schedule; no maintenance action required."

    expected_unplanned_cost = prob * UNPLANNED_BREAKDOWN_COST_USD
    expected_net_savings = expected_unplanned_cost - PREVENTIVE_INSPECTION_COST_USD
    physics = compute_physics_summary(record)

    return {
        "failure_probability": round(prob, 6),
        "will_fail": prob >= thr,
        "decision_threshold": round(thr, 4),
        "risk_tier": tier,
        "recommended_action": action,
        "expected_cost_if_ignored_usd": round(expected_unplanned_cost, 2),
        "expected_net_savings_if_intervened_usd": round(expected_net_savings, 2),
        "physics_telemetry": {
            "temp_diff_k": physics["temp_diff_k"],
            "mechanical_power_w": physics["mechanical_power_w"],
            "overstrain_nm_min": physics["overstrain_nm_min"],
            "overstrain_limit_nm_min": physics["overstrain_limit_nm_min"],
            "overstrain_utilization_pct": physics["overstrain_utilization_pct"],
        },
        "likely_physical_drivers": physics["likely_physical_drivers"],
    }


def evaluate_threshold_economics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    preventive_cost: float = PREVENTIVE_INSPECTION_COST_USD,
    breakdown_cost: float = UNPLANNED_BREAKDOWN_COST_USD,
) -> dict[str, float]:
    """Compute classification and maintenance-cost economics at a fixed probability threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Cost model: every predicted failure triggers preventive service ($180);
    # every missed failure causes an unplanned breakdown ($4,500).
    ml_total_cost = (tp + fp) * preventive_cost + fn * breakdown_cost
    reactive_baseline_cost = (tp + fn) * breakdown_cost
    savings_usd = reactive_baseline_cost - ml_total_cost
    savings_pct = (100.0 * savings_usd / reactive_baseline_cost) if reactive_baseline_cost > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ml_total_cost_usd": round(ml_total_cost, 2),
        "reactive_baseline_cost_usd": round(reactive_baseline_cost, 2),
        "net_savings_usd": round(savings_usd, 2),
        "net_savings_pct": round(savings_pct, 2),
    }


def find_cost_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Sweep probability thresholds to minimize total expected maintenance + breakdown cost."""
    best: dict[str, float] | None = None
    for thr in np.linspace(0.05, 0.90, 86):
        metrics = evaluate_threshold_economics(y_true, y_prob, float(thr))
        if best is None or metrics["ml_total_cost_usd"] < best["ml_total_cost_usd"]:
            best = metrics
        elif metrics["ml_total_cost_usd"] == best["ml_total_cost_usd"] and metrics["f1"] > best["f1"]:
            best = metrics
    assert best is not None
    return best
