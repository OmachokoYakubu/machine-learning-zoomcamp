"""AWS Lambda Serverless ONNX Runtime handler for MillGuard (Module 9 style)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from model import assess_maintenance_action, records_to_matrix, sha256_file

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(Path(__file__).resolve().parent / "artifacts")))
_SESSION: ort.InferenceSession | None = None
_INPUT_NAME: str = ""
_ONNX_SHA256: str = ""
_THRESHOLD: float = 0.25


def _ensure_loaded() -> None:
    global _SESSION, _INPUT_NAME, _ONNX_SHA256, _THRESHOLD
    if _SESSION is not None:
        return
    onnx_path = ARTIFACTS_DIR / "model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX artifact not found at {onnx_path}")
    _SESSION = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    _INPUT_NAME = _SESSION.get_inputs()[0].name
    _ONNX_SHA256 = sha256_file(onnx_path)
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if metrics_path.exists():
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        _THRESHOLD = float(meta.get("decision_threshold", 0.25))


def lambda_handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    """Handle direct Lambda invocations or API Gateway proxy JSON payloads."""
    _ensure_loaded()
    assert _SESSION is not None

    if "body" in event and isinstance(event["body"], str):
        payload = json.loads(event["body"])
        is_http = True
    else:
        payload = event
        is_http = False

    X, _ = records_to_matrix([payload])
    outputs = _SESSION.run(None, {_INPUT_NAME: X.astype(np.float32)})
    raw_probs = outputs[1]
    prob = float(raw_probs[0][1]) if isinstance(raw_probs, list) else float(np.asarray(raw_probs)[0, 1])

    result = assess_maintenance_action(prob, _THRESHOLD, payload)
    result["inference_engine"] = "onnxruntime-lambda"
    result["model_sha256"] = _ONNX_SHA256

    if is_http:
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(result),
        }
    return result
