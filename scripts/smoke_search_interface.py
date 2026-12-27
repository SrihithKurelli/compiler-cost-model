#!/usr/bin/env python3
"""Run one deterministic search-interface request with a supplied LSTM checkpoint."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--fixture",
        default="tests/fixtures/search_interface_smoke.json",
    )
    parser.add_argument("--tiramisu-root", default=".")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    fixture_path = Path(args.fixture)
    if not fixture_path.is_absolute():
        fixture_path = root / fixture_path
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload = "\n".join(
        json.dumps(fixture[key], separators=(",", ":"))
        for key in ("program_json", "no_sched_json", "schedule_json")
    ) + "\n"

    env = os.environ.copy()
    interface_dir = root / "looper_search_interface"
    env.update({
        "MODEL_WEIGHTS_PATH": str(checkpoint),
        "TIRAMISU_ROOT": str(Path(args.tiramisu_root).resolve()),
        "LOOPER_TORCH_THREADS": "1",
        "LOOPER_REPRESENTATION_CACHE_SIZE": "2",
        "PYTHONPATH": str(interface_dir) + os.pathsep + env.get("PYTHONPATH", ""),
    })
    completed = subprocess.run(
        [sys.executable, str(interface_dir / "main.py")],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
        check=True,
    )
    lines = completed.stdout.strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError(f"Expected one prediction line, got {len(lines)}")
    prediction = float(lines[0])
    if not math.isfinite(prediction):
        raise ValueError(f"Search interface returned non-finite prediction: {prediction}")
    print(json.dumps({
        "checkpoint": str(checkpoint),
        "prediction": prediction,
        "stdout_lines": len(lines),
        "stderr": completed.stderr,
    }, indent=2))


if __name__ == "__main__":
    main()
