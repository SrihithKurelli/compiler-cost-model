#!/usr/bin/env python3
"""Validate the immutable common-data bundle before a staged duration run."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

def verify(root: Path) -> dict:
    metadata_path = root / "runs/matched_seed42_5000_1000/experiment_metadata.json"
    split_path = root / "data/processed/validation_split_seed314159.json"
    train = root / "data/processed/looperset_train_common_seed42.jsonl.gz"
    tune = root / "data/processed/looperset_validation_tune_common_seed42.jsonl.gz"
    test = root / "data/processed/looperset_validation_test_common_seed42.jsonl.gz"
    for path in (metadata_path, split_path, train, tune, test):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Required source artifact missing/empty: {path}")
    metadata = json.loads(metadata_path.read_text())
    split = json.loads(split_path.read_text())
    if metadata.get("dataset_revision") != "d97fc54":
        raise ValueError("Unexpected dataset revision")
    if metadata.get("candidate_training_programs") != 5000:
        raise ValueError("Expected exactly 5,000 candidate training programs")
    if metadata.get("seed") != 42 or metadata.get("dataset_sampling_seed") != 42:
        raise ValueError("Expected sampling/model seed 42")
    if metadata.get("device") != "cpu":
        raise ValueError("Expected CPU experiment")
    if split.get("input_programs") != 1000 or split.get("tuning_programs") != 500 or split.get("heldout_test_programs") != 500:
        raise ValueError("Expected 1,000 candidates split into 500 tuning / 500 test")
    tuning = set(split.get("tuning_program_names", []))
    heldout = set(split.get("heldout_test_program_names", []))
    if len(tuning) != 500 or len(heldout) != 500 or tuning & heldout:
        raise ValueError("Tuning/test program identities are incomplete or overlap")
    for path in (train, tune, test):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            stream.readline()
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (metadata_path, split_path, train, tune, test)}
    return {"dataset_revision": "d97fc54", "train_candidates": 5000, "tuning_programs": 500, "test_programs": 500, "seed": 42, "device": "cpu", "sha256": hashes}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
