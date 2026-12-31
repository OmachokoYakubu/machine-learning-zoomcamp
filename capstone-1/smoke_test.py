#!/usr/bin/env python3
"""End-to-end HTTP smoke test for MillGuard (local, Docker, Kubernetes, or Cloud Run)."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Any


def _request(url: str, payload: dict[str, Any] | None = None) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read().decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running MillGuard API.")
    parser.add_argument("--url", default="http://127.0.0.1:9696", help="Base URL of MillGuard service.")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    # 1. Interactive console HTML
    status, html = _request(f"{base}/")
    assert status == 200 and "MillGuard" in html, f"Unexpected GET / status={status}"
    print(f"[PASS] GET / ({len(html):,} bytes)")

    # 2. Health check
    status, body = _request(f"{base}/health")
    health = json.loads(body)
    assert status == 200 and health["status"] == "ok", f"Unhealthy response: {health}"
    print(
        f"[PASS] GET /health -> engine={health['inference_engine']} "
        f"champion={health['champion_family']} thr={health['decision_threshold']}"
    )

    # 3. Healthy nominal cycle
    healthy_payload = {
        "product_type": "M",
        "air_temp_k": 298.8,
        "process_temp_k": 309.5,
        "rotational_speed_rpm": 1550.0,
        "torque_nm": 40.0,
        "tool_wear_min": 45.0,
    }
    status, body = _request(f"{base}/predict", healthy_payload)
    healthy = json.loads(body)
    assert status == 200 and 0.0 <= healthy["failure_probability"] <= 1.0
    print(
        f"[PASS] POST /predict (healthy) -> p={healthy['failure_probability']:.4f} "
        f"tier={healthy['risk_tier']} engine={healthy['inference_engine']}"
    )

    # 4. High-risk heat-dissipation + overstrain cycle (ONNX vs pickle parity check)
    risky_payload = {
        "product_type": "L",
        "air_temp_k": 303.4,
        "process_temp_k": 311.2,
        "rotational_speed_rpm": 1290.0,
        "torque_nm": 63.0,
        "tool_wear_min": 218.0,
    }
    _, body_onnx = _request(f"{base}/predict?engine=onnx", risky_payload)
    _, body_pkl = _request(f"{base}/predict?engine=pickle", risky_payload)
    risky_onnx = json.loads(body_onnx)
    risky_pkl = json.loads(body_pkl)
    diff = abs(risky_onnx["failure_probability"] - risky_pkl["failure_probability"])
    assert risky_onnx["will_fail"] is True, f"Expected risky cycle to flag failure: {risky_onnx}"
    assert risky_onnx["failure_probability"] > healthy["failure_probability"]
    assert diff < 1e-3, f"ONNX vs pickle mismatch: {diff}"
    print(
        f"[PASS] POST /predict (risky) -> p_onnx={risky_onnx['failure_probability']:.4f} "
        f"p_pkl={risky_pkl['failure_probability']:.4f} (diff={diff:.2e}) tier={risky_onnx['risk_tier']}"
    )

    # 5. Batch shift scoring
    status, body = _request(f"{base}/predict/batch", {"cycles": [healthy_payload, risky_payload]})
    batch = json.loads(body)
    assert status == 200 and batch["cycle_count"] == 2 and batch["flagged_for_maintenance"] >= 1
    print(
        f"[PASS] POST /predict/batch -> cycles={batch['cycle_count']} "
        f"flagged={batch['flagged_for_maintenance']} savings=${batch['estimated_preventive_net_savings_usd']:.0f}"
    )

    print("All MillGuard smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
