import gzip
import json

import pytest

from scripts.create_matched_identity_manifest import build_manifest


def _write_split(path, names):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for name in names:
            program = {
                "program_name": name,
                "schedules_list": [
                    {"transformations_list": []},
                    {"transformations_list": [{"type": "tiling"}]},
                ],
            }
            stream.write(json.dumps(program) + "\n")


def test_manifest_checks_program_and_schedule_identities(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    tune = tmp_path / "tune.jsonl.gz"
    test = tmp_path / "test.jsonl.gz"
    _write_split(train, ["tr1", "tr2"])
    _write_split(tune, ["tu1"])
    _write_split(test, ["te1"])

    manifest = build_manifest(train, tune, test, expected=(2, 1, 1))
    assert manifest["overlap_counts"] == {
        "train_tune": 0, "train_test": 0, "tune_test": 0
    }
    assert manifest["splits"]["train"]["program_count"] == 2
    assert manifest["splits"]["train"]["schedule_count"] == 4
    assert manifest["splits"]["train"]["identity_schedule_count"] == 2
    assert len(manifest["splits"]["train"]["schedule_identity_sha256"]) == 64


def test_manifest_rejects_cross_split_program_overlap(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    tune = tmp_path / "tune.jsonl.gz"
    test = tmp_path / "test.jsonl.gz"
    _write_split(train, ["same"])
    _write_split(tune, ["same"])
    _write_split(test, ["te1"])

    with pytest.raises(ValueError, match="overlap"):
        build_manifest(train, tune, test, expected=(1, 1, 1))


def test_manifest_rejects_program_without_exactly_one_identity_schedule(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    tune = tmp_path / "tune.jsonl.gz"
    test = tmp_path / "test.jsonl.gz"
    _write_split(train, ["tr1"])
    _write_split(tune, ["tu1"])
    _write_split(test, ["te1"])
    with gzip.open(train, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "program_name": "tr1",
            "schedules_list": [
                {"transformations_list": [{"type": "tiling"}]},
                {"transformations_list": [{"type": "reversal"}]},
            ],
        }) + "\n")

    with pytest.raises(ValueError, match="exactly one identity"):
        build_manifest(train, tune, test, expected=(1, 1, 1))
