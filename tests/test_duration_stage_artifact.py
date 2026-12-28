import csv
import gzip
import json
from pathlib import Path

import pytest

from scripts.verify_duration_stage_artifact import verify


def _bundle(root: Path, *, overlap: bool = False, mismatch_jsonl: bool = False):
    base = root / "runs/matched_seed42_5000_1000"
    audit = base / "audit"
    data = root / "data/processed"
    audit.mkdir(parents=True)
    data.mkdir(parents=True)
    (base / "experiment_metadata.json").write_text(json.dumps({
        "dataset_revision": "d97fc54",
        "candidate_training_programs": 5000,
        "candidate_validation_programs_before_tune_test_split": 1000,
        "seed": 42,
        "dataset_sampling_seed": 42,
        "device": "cpu",
        "epochs_per_model": 20,
    }))
    train_names = [f"train{i}" for i in range(5000)]
    tune = [f"t{i}" for i in range(500)]
    test = ([f"t{i}" for i in range(500)] if overlap else [f"x{i}" for i in range(500)])
    with (audit / "train_programs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["program_name"])
        writer.writerows([[name] for name in train_names])
    (data / "validation_split_seed314159.json").write_text(json.dumps({
        "input_programs": 1000,
        "tuning_programs": 500,
        "heldout_test_programs": 500,
        "seed": 314159,
        "tuning_program_names": tune,
        "heldout_test_program_names": test,
    }))
    datasets = (
        ("looperset_train_common_seed42.jsonl.gz", train_names),
        ("looperset_validation_tune_common_seed42.jsonl.gz", tune),
        ("looperset_validation_test_common_seed42.jsonl.gz", test),
    )
    for filename, names in datasets:
        if mismatch_jsonl and filename.startswith("looperset_validation_tune"):
            names = ["unexpected"] + names[1:]
        with gzip.open(data / filename, "wt", encoding="utf-8") as stream:
            for name in names:
                stream.write(json.dumps({"program_name": name}) + "\n")


def test_valid_bundle(tmp_path):
    _bundle(tmp_path)
    result = verify(tmp_path)
    assert result["train_candidates"] == 5000
    assert result["tuning_programs"] == result["test_programs"] == 500


def test_rejects_overlapping_programs(tmp_path):
    _bundle(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="overlap"):
        verify(tmp_path)


def test_rejects_jsonl_identity_mismatch(tmp_path):
    _bundle(tmp_path, mismatch_jsonl=True)
    with pytest.raises(ValueError, match="identities"):
        verify(tmp_path)


def test_rejects_wrong_dataset_sampling_seed(tmp_path):
    _bundle(tmp_path)
    path = tmp_path / "runs/matched_seed42_5000_1000/experiment_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["dataset_sampling_seed"] = 15
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="dataset sampling seed 42"):
        verify(tmp_path)


def test_source_model_seed_is_distinct_from_dataset_sampling_seed(tmp_path):
    _bundle(tmp_path)
    path = tmp_path / "runs/matched_seed42_5000_1000/experiment_metadata.json"
    metadata = json.loads(path.read_text())
    metadata["seed"] = 2026
    metadata["dataset_sampling_seed"] = 42
    path.write_text(json.dumps(metadata))
    result = verify(tmp_path)
    assert result["dataset_sampling_seed"] == 42
    assert result["source_experiment_model_seed"] == 2026


def test_rejects_train_validation_overlap(tmp_path):
    _bundle(tmp_path)
    path = tmp_path / "runs/matched_seed42_5000_1000/audit/train_programs.csv"
    with path.open("a") as stream:
        stream.write("t0\n")
    with pytest.raises(ValueError, match="cardinality|overlap"):
        verify(tmp_path)


def test_rejects_wrong_split_seed(tmp_path):
    _bundle(tmp_path)
    path = tmp_path / "data/processed/validation_split_seed314159.json"
    split = json.loads(path.read_text())
    split["seed"] = 42
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="split seed 314159"):
        verify(tmp_path)



def test_valid_bundle_writes_complete_tree_checksum_manifest(tmp_path):
    import hashlib

    _bundle(tmp_path)
    result = verify(tmp_path)
    manifest = tmp_path / "SHA256SUMS"
    assert manifest.is_file()
    lines = [line for line in manifest.read_text().splitlines() if line.strip()]
    assert len(lines) == 6
    assert len(result["artifact_tree_sha256"]) == 6
    for line in lines:
        expected, relative = line.split(None, 1)
        path = tmp_path / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
