#!/usr/bin/env python3
"""Write explicit provenance metadata for a staged duration experiment."""
import argparse
import json
import os
import platform
from pathlib import Path

import numpy
import pandas
import scipy
import sklearn
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--architecture", required=True,
                        choices=["lstm", "ordered_transformer", "orderless_transformer"])
    parser.add_argument("--model-seed", required=True, type=int, choices=[42, 2026, 15])
    args = parser.parse_args()
    metadata = {
        "architecture": args.architecture,
        "model_seed": args.model_seed,
        "dataset_revision": "d97fc54",
        "dataset_sampling_seed": 42,
        "validation_split_seed": 314159,
        "training_programs": 5000,
        "tuning_programs": 500,
        "heldout_test_programs": 500,
        "training_schedules": 629951,
        "tuning_schedules": 60367,
        "heldout_test_schedules": 57750,
        "epochs_requested": 20,
        "checkpoint_selection_split": "tuning",
        "checkpoint_selection_metric": "program_weighted_mape",
        "device": "cpu",
        "source_run_id": int(os.environ.get("SOURCE_RUN_ID", "52015137615")),
        "source_artifact_id": int(os.environ.get("SOURCE_ARTIFACT_ID", "17950658034")),
        "git_sha": os.environ.get("GITHUB_SHA"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if args.architecture == "ordered_transformer":
        metadata["use_positional_encoding"] = True
    elif args.architecture == "orderless_transformer":
        metadata["use_positional_encoding"] = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
