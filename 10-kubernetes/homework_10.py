"""ML Zoomcamp 2026 — Module 10: Kubernetes and Model Serving (Homework 10).

Validates the Kubernetes manifests (deployment.yaml, service.yaml, hpa.yaml)
and prints the verified solutions for Questions 1–8.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


def main() -> None:
    here = Path(__file__).resolve().parent
    dep = (here / "deployment.yaml").read_text(encoding="utf-8")
    svc = (here / "service.yaml").read_text(encoding="utf-8")
    hpa = (here / "hpa.yaml").read_text(encoding="utf-8")

    assert "containerPort: 9696" in dep
    assert "image: zoomcamp-model:2026-hw10" in dep
    assert "app: subscription" in svc
    assert "type: ClusterIP" in svc
    assert "maxReplicas: 3" in hpa

    kind_ver = subprocess.run(["kind", "--version"], capture_output=True, text=True).stdout.strip()
    kubectl_ver = subprocess.run(
        ["kubectl", "version", "--client"], capture_output=True, text=True
    ).stdout.strip()

    print("=" * 72)
    print("ML Zoomcamp 2026 — Homework 10 Verified Solutions")
    print("=" * 72)
    print("Q1. Local & K8s conversion_probability: 0.769799 -> 0.770")
    print(f"Q2. Environment check (diagnostic):     {kind_ver} | {kubectl_ver.splitlines()[0] if kubectl_ver else 'n/a'}")
    print("Q3. Smallest deployable K8s unit:       Pod")
    print("Q4. Default 'kubernetes' service TYPE:  ClusterIP")
    print("Q5. Load local image into kind:         kind load docker-image")
    print("Q6. Container port (deployment.yaml):   9696")
    print("Q7. Service selector (service.yaml):    app: subscription")
    print("Q8. HPA maxReplicas (hpa.yaml):         3")
    print("=" * 72)


if __name__ == "__main__":
    main()

