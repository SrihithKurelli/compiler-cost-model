#!/usr/bin/env python3
"""Validate the immutable common-data bundle before a staged duration run."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

def verify(root: Path) -> dict:
    metadata_path = root / "runs/matched_seed42_5000_1000/experiment_metadata.json"
    split_path = root / "data/processed/validation_split_seed314159.json"
    train_programs_path = root / "runs/matched_seed42_5000_1000/audit/train_programs.csv"
    train = root / "data/processed/looperset_train_common_seed42.jsonl.gz"
    tune = root / "data/processed/looperset_validation_tune_common_seed42.jsonl.gz"
    test = root / "data/processed/looperset_validation_test_common_seed42.jsonl.gz"
    for path in (metadata_path, split_path, train_programs_path, train, tune, test):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Required source artifact missing/empty: {path}")
    metadata = json.loads(metadata_path.read_text())
    split = json.loads(split_path.read_text())
    if metadata.get("dataset_revision") != "d97fc54":
        raise ValueError("Unexpected dataset revision")
    if metadata.get("candidate_training_programs") != 5000 or metadata.get("candidate_validation_programs_before_tune_test_split") != 1000:
        raise ValueError("Expected 5,000 training and 1,000 validation candidates")
    if metadata.get("dataset_sampling_seed") != 42:
        raise ValueError("Expected dataset sampling seed 42")
    if metadata.get("epochs_per_model") != 20:
        raise ValueError("Expected exactly 20 epochs per model")
    if metadata.get("device") != "cpu":
        raise ValueError("Expected CPU experiment")
    if split.get("seed") != 314159:
        raise ValueError("Expected validation split seed 314159")
    if split.get("input_programs") != 1000 or split.get("tuning_programs") != 500 or split.get("heldout_test_programs") != 500:
        raise ValueError("Expected 1,000 candidates split into 500 tuning / 500 test")
    tuning = set(split.get("tuning_program_names", []))
    heldout = set(split.get("heldout_test_program_names", []))
    with train_programs_path.open(newline="") as stream:
        training = {row["program_name"] for row in csv.DictReader(stream)}
    if len(training) != 5000 or len(tuning) != 500 or len(heldout) != 500:
        raise ValueError("Train/tuning/test program identities have unexpected cardinality")
    if training & tuning or training & heldout or tuning & heldout:
        raise ValueError("Train/tuning/test program identities overlap")
    decompressed_lines = {}
    expected_names = {
        train: training,
        tune: tuning,
        test: heldout,
    }
    for path, expected in expected_names.items():
        observed = set()
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(f"Blank JSONL record in {path} at line {line_number}")
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL in {path} at line {line_number}") from exc
                name = record.get("program_name")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Missing program_name in {path} at line {line_number}")
                if name in observed:
                    raise ValueError(f"Duplicate program_name {name} in {path}")
                observed.add(name)
                count += 1
        if observed != expected:
            missing = sorted(expected - observed)[:5]
            unexpected = sorted(observed - expected)[:5]
            raise ValueError(
                f"Program identities in {path.name} do not match split metadata "
                f"(missing={missing}, unexpected={unexpected})"
            )
        decompressed_lines[path.name] = count
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (metadata_path, split_path, train_programs_path, train, tune, test)}
    # The immutable source bundle predates per-artifact SHA256SUMS files. Pin its
    # GitHub artifact digest in the workflow, then create a deterministic local
    # tree manifest so subsequent checkpoint audits also cover every extracted file.
    artifact_tree_hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            artifact_tree_hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = root / "SHA256SUMS"
    manifest_path.write_text(
        "".join(f"{digest}  {relative}\\n" for relative, digest in artifact_tree_hashes.items()),
        encoding="utf-8",
    )
    return {
        "dataset_revision": "d97fc54",
        "train_candidates": 5000,
        "tuning_programs": 500,
        "test_programs": 500,
        "seed": 42,  # Backward-compatible alias for dataset_sampling_seed.
        "dataset_sampling_seed": 42,
        "source_experiment_model_seed": metadata.get("seed"),
        "device": "cpu",
        "decompressed_lines": decompressed_lines,
        "sha256": hashes,
        "artifact_tree_sha256": artifact_tree_hashes,
        "artifact_tree_manifest": "SHA256SUMS",
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
