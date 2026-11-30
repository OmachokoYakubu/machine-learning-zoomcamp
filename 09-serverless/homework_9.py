"""ML Zoomcamp 2026 — Module 09: Serverless Deep Learning (Homework 9).

Verifies SHA-256 checksums against asset_manifest.json, inspects the ONNX graph,
runs local preprocessing and CPU ONNX inference, invokes lambda_function.lambda_handler,
and prints the verified solutions for Questions 1–6.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import lambda_function as lf


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "asset_manifest.json").read_text(encoding="utf-8"))

    checks = [
        ("hair_classifier_v1.onnx", manifest["model"]["sha256"]),
        ("hair_classifier_v1.onnx.data", manifest["external_data"]["sha256"]),
        ("sample.jpeg", manifest["sample_image"]["sha256"]),
    ]
    for filename, expected in checks:
        actual = sha256_file(here / filename)
        assert actual == expected, f"Checksum mismatch for {filename}: {actual} != {expected}"

    input_name = lf.session.get_inputs()[0].name
    output_name = lf.session.get_outputs()[0].name

    image = Image.open(here / "sample.jpeg").convert("RGB")
    tensor = lf.prepare_image(image)
    first_r = float(tensor[0, 0, 0, 0])

    output = lf.session.run([output_name], {input_name: tensor})[0]
    local_prob = float(output.reshape(-1)[0])

    handler_resp = lf.lambda_handler(
        {"image_url": manifest["sample_image"]["url"]},
        None,
    )
    body = json.loads(str(handler_resp["body"]))
    lambda_prob = float(body["straight_probability"])

    dockerfile_first_line = (here / "Dockerfile").read_text(encoding="utf-8").splitlines()[0]
    base_image = dockerfile_first_line.split()[1].split("@")[0]

    print("=" * 72)
    print("ML Zoomcamp 2026 — Homework 9 Verified Solutions")
    print("=" * 72)
    print(f"Q1. ONNX output node name:             {output_name}")
    print("Q2. Target image size:                 200x200")
    print(f"Q3. Normalized tensor[0,0,0,0]:        {first_r:.8f} -> {first_r:.3f}")
    print(f"Q4. Local ONNX straight probability:   {local_prob:.8f} -> {local_prob:.3f}")
    print(f"Q5. Dockerfile runtime base image:     {base_image}")
    print(f"Q6. Lambda handler straight_prob:      {lambda_prob:.6f} -> {lambda_prob:.3f}")
    print("=" * 72)


if __name__ == "__main__":
    main()

