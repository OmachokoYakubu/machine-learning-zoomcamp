"""FastAPI inference service and interactive CNC Telemetry Console for MillGuard."""
from __future__ import annotations

import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from model import (
    FEATURE_NAMES,
    PREVENTIVE_INSPECTION_COST_USD,
    UNPLANNED_BREAKDOWN_COST_USD,
    assess_maintenance_action,
    records_to_matrix,
    sha256_file,
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
STATIC_DIR = ROOT_DIR / "static"


class TelemetryRequest(BaseModel):
    product_type: Literal["L", "M", "H"] = Field(
        ...,
        description="Product quality tier: L (Low, 60%), M (Medium, 30%), or H (High, 10%).",
    )
    air_temp_k: float = Field(
        ..., ge=250.0, le=350.0, description="Ambient shop-floor air temperature in Kelvin (typical 295–305 K)."
    )
    process_temp_k: float = Field(
        ..., ge=250.0, le=380.0, description="Spindle process temperature in Kelvin (typical 305–314 K)."
    )
    rotational_speed_rpm: float = Field(
        ..., ge=100.0, le=5000.0, description="Spindle rotational speed in RPM (typical 1,168–2,886 rpm)."
    )
    torque_nm: float = Field(
        ..., ge=0.0, le=150.0, description="Spindle cutting torque in Newton-meters (typical 3.8–76.6 Nm)."
    )
    tool_wear_min: float = Field(
        ..., ge=0.0, le=400.0, description="Cumulative cutting tool wear in minutes (typical 0–253 min)."
    )

    @model_validator(mode="after")
    def validate_thermal_order(self) -> "TelemetryRequest":
        if self.process_temp_k < self.air_temp_k:
            raise ValueError("process_temp_k must be greater than or equal to air_temp_k")
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "product_type": "M",
                    "air_temp_k": 298.8,
                    "process_temp_k": 309.2,
                    "rotational_speed_rpm": 1520.0,
                    "torque_nm": 41.2,
                    "tool_wear_min": 65.0,
                },
                {
                    "product_type": "L",
                    "air_temp_k": 303.2,
                    "process_temp_k": 311.0,
                    "rotational_speed_rpm": 1310.0,
                    "torque_nm": 61.5,
                    "tool_wear_min": 215.0,
                },
            ]
        }
    }


class BatchTelemetryRequest(BaseModel):
    cycles: list[TelemetryRequest] = Field(..., min_length=1, max_length=168)


class ModelRuntime:
    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.bundle: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.model: Any = None
        self.model_bin_sha256: str = ""
        self.onnx_session: ort.InferenceSession | None = None
        self.onnx_input_name: str = ""
        self.onnx_sha256: str = ""
        self.decision_threshold: float = 0.25
        self.champion_family: str = "unknown"

    def load(self) -> None:
        model_path = self.artifacts_dir / "model.bin"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python train.py` first."
            )
        with model_path.open("rb") as f:
            self.bundle = pickle.load(f)
        self.model = self.bundle["model"]
        self.champion_family = str(self.bundle.get("champion_family", "unknown"))
        self.decision_threshold = float(self.bundle.get("decision_threshold", 0.25))
        self.model_bin_sha256 = sha256_file(model_path)

        metrics_path = self.artifacts_dir / "metrics.json"
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        onnx_path = self.artifacts_dir / "model.onnx"
        if onnx_path.exists():
            self.onnx_session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            self.onnx_input_name = self.onnx_session.get_inputs()[0].name
            self.onnx_sha256 = sha256_file(onnx_path)

    def predict_proba_matrix(self, X: np.ndarray, engine: str = "auto") -> tuple[np.ndarray, str]:
        use_onnx = (engine == "onnx") or (engine == "auto" and self.onnx_session is not None)
        if use_onnx:
            if self.onnx_session is None:
                raise HTTPException(status_code=400, detail="ONNX runtime artifact is not loaded.")
            outputs = self.onnx_session.run(None, {self.onnx_input_name: X.astype(np.float32)})
            raw_probs = outputs[1]
            if isinstance(raw_probs, list):
                probs = np.array([float(d[1]) for d in raw_probs], dtype=np.float64)
            else:
                probs = np.asarray(raw_probs, dtype=np.float64)[:, 1]
            return probs, "onnxruntime"
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model runtime is not initialized.")
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)
        return probs, "pickle"


runtime = ModelRuntime(ARTIFACTS_DIR)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="MillGuard — CNC Predictive Maintenance API",
    description=(
        "Industrial CNC milling failure risk prediction & cost-optimal maintenance dispatch service "
        "(DataTalks.Club ML Zoomcamp 2026 Capstone 1). Supports ONNX Runtime and scikit-learn/GBDT inference."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI console static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "millguard-predictive-maintenance",
        "champion_family": runtime.champion_family,
        "inference_engine": "onnxruntime" if runtime.onnx_session is not None else "pickle",
        "decision_threshold": runtime.decision_threshold,
        "feature_count": len(FEATURE_NAMES),
        "model_bin_sha256": runtime.model_bin_sha256,
        "onnx_sha256": runtime.onnx_sha256 or None,
        "held_out_test": runtime.metrics.get("held_out_test", {}),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return {
        "champion_family": runtime.champion_family,
        "decision_threshold": runtime.decision_threshold,
        "feature_names": list(FEATURE_NAMES),
        "economics": {
            "preventive_inspection_cost_usd": PREVENTIVE_INSPECTION_COST_USD,
            "unplanned_breakdown_cost_usd": UNPLANNED_BREAKDOWN_COST_USD,
        },
        "metrics": runtime.metrics,
    }


@app.post("/predict")
def predict_single(
    payload: TelemetryRequest,
    engine: Literal["auto", "onnx", "pickle"] = Query(
        "auto", description="Inference backend: auto (ONNX preferred), onnx, or pickle."
    ),
) -> dict[str, Any]:
    record = payload.model_dump()
    X, _ = records_to_matrix([record])
    probs, used_engine = runtime.predict_proba_matrix(X, engine=engine)
    result = assess_maintenance_action(float(probs[0]), runtime.decision_threshold, record)
    result["champion_family"] = runtime.champion_family
    result["inference_engine"] = used_engine
    result["model_sha256"] = runtime.onnx_sha256 if used_engine == "onnxruntime" else runtime.model_bin_sha256
    return result


@app.post("/predict/batch")
def predict_batch(
    payload: BatchTelemetryRequest,
    engine: Literal["auto", "onnx", "pickle"] = Query("auto"),
) -> dict[str, Any]:
    records = [c.model_dump() for c in payload.cycles]
    X, _ = records_to_matrix(records)
    probs, used_engine = runtime.predict_proba_matrix(X, engine=engine)

    predictions: list[dict[str, Any]] = []
    tier_counts = {
        "normal_run": 0,
        "schedule_inspection": 0,
        "replace_tool_soon": 0,
        "immediate_halt": 0,
    }
    flagged = 0
    total_expected_unplanned_cost = 0.0
    total_positive_savings = 0.0

    for idx, (rec, prob) in enumerate(zip(records, probs)):
        item = assess_maintenance_action(float(prob), runtime.decision_threshold, rec)
        item["cycle_index"] = idx
        tier_counts[item["risk_tier"]] += 1
        if item["will_fail"]:
            flagged += 1
            total_positive_savings += max(0.0, item["expected_net_savings_if_intervened_usd"])
        total_expected_unplanned_cost += item["expected_cost_if_ignored_usd"]
        predictions.append(item)

    return {
        "cycle_count": len(predictions),
        "flagged_for_maintenance": flagged,
        "tier_counts": tier_counts,
        "total_expected_unplanned_cost_usd": round(total_expected_unplanned_cost, 2),
        "estimated_preventive_net_savings_usd": round(total_positive_savings, 2),
        "champion_family": runtime.champion_family,
        "inference_engine": used_engine,
        "predictions": predictions,
    }
