import json
import sys

from scripts.write_duration_metadata import main


def test_duration_metadata_keeps_model_and_dataset_seeds_distinct(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_RUN_ID", "52015137615")
    monkeypatch.setenv("SOURCE_ARTIFACT_ID", "17950658034")
    monkeypatch.setenv("GITHUB_SHA", "deadbeef")
    monkeypatch.setattr(sys, "argv", [
        "write_duration_metadata.py",
        "--output", str(tmp_path),
        "--architecture", "lstm",
        "--model-seed", "15",
    ])

    main()
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["model_seed"] == 15
    assert metadata["dataset_sampling_seed"] == 42
    assert metadata["validation_split_seed"] == 314159
    assert metadata["source_run_id"] == 52015137615
    assert metadata["source_artifact_id"] == 17950658034
    assert metadata["device"] == "cpu"


def test_transformer_metadata_records_positional_encoding(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "write_duration_metadata.py",
        "--output", str(tmp_path),
        "--architecture", "orderless_transformer",
        "--model-seed", "2026",
    ])
    main()
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["model_seed"] == 2026
    assert metadata["use_positional_encoding"] is False
