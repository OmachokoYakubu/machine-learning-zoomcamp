#!/usr/bin/env python3
"""Download and verify the UCI #601 AI4I 2020 Predictive Maintenance Dataset."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "ai4i2020.csv"
EXPECTED_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(output: Path = DEFAULT_OUTPUT, force: bool = False) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or force:
        print(f"Downloading UCI #601 AI4I 2020 dataset from {UCI_URL} ...")
        req = urllib.request.Request(UCI_URL, headers={"User-Agent": "MillGuard-Capstone/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            output.write_bytes(resp.read())
    digest = sha256_file(output)
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {output}: expected {EXPECTED_SHA256}, got {digest}"
        )
    print(f"Verified dataset: {output} ({output.stat().st_size:,} bytes, sha256={digest})")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify AI4I 2020 dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()
    ensure_dataset(args.output, force=args.force)


if __name__ == "__main__":
    main()
