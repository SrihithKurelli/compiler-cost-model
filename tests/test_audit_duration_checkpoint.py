import json

import pytest
import torch

from scripts.audit_duration_checkpoint import _audit_internal_checksums, audit_checkpoint


def _history(values, *, include_best=False):
    rows = []
    best = float("inf")
    for epoch, value in enumerate(values, start=1):
        best = min(best, value)
        row = {"epoch": epoch, "valid_program_mape": value}
        if include_best:
            row["best_valid_program_mape"] = best
        rows.append(row)
    return rows





def _write_checksums(root, *, include=None):
    import hashlib
    from pathlib import Path

    root = Path(root)
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    if include is not None:
        selected = set(include)
        paths = [path for path in paths if path.relative_to(root).as_posix() in selected]
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}"
        for path in paths
    ]
    (root / "SHA256SUMS").write_text("\n".join(lines) + ("\n" if lines else ""))


def _source(path):
    path.write_text(json.dumps({
        "dataset_revision": "d97fc54",
        "seed": 42,
        "device": "cpu",
        "decompressed_lines": {
            "looperset_train_common_seed42.jsonl.gz": 5000,
            "looperset_validation_tune_common_seed42.jsonl.gz": 500,
            "looperset_validation_test_common_seed42.jsonl.gz": 500,
        },
        "sha256": {
            "data/processed/looperset_train_common_seed42.jsonl.gz": "1" * 64,
            "data/processed/looperset_validation_tune_common_seed42.jsonl.gz": "2" * 64,
            "data/processed/looperset_validation_test_common_seed42.jsonl.gz": "3" * 64,
            "data/processed/validation_split_seed314159.json": "4" * 64,
        },
    }))
    _write_checksums(path.parent)


def test_transformer_checkpoint_metadata_matches_selected_epoch(tmp_path):
    history = _history([20.0] * 9 + [10.0] + [11.0] * 10)
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(history))
    checkpoint_path = tmp_path / "best_transformer.pt"
    torch.save({
        "model_state_dict": {"weight": torch.ones(2)},
        "context_mean": torch.zeros(4),
        "context_std": torch.ones(4),
        "epoch": 10,
        "valid_mape": 10.0,
        "model_config": {"use_positional_encoding": True},
    }, checkpoint_path)
    source = tmp_path / "source_integrity.json"
    _source(source)
    result = audit_checkpoint(
        tmp_path, history_path, checkpoint_path, source,
        "ordered_transformer", 15,
    )
    assert result["selected_epoch"] == 10
    assert result["checkpoint_metadata"]["embedded_epoch_metadata"] is True


def test_lstm_tie_uses_last_minimum_and_validates_log(tmp_path):
    values = [20.0] * 9 + [10.0] + [11.0] + [10.0] + [12.0] * 8
    history = _history(values, include_best=True)
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(history))
    checkpoint_path = tmp_path / "best_lstm.pt"
    torch.save({"weight": torch.ones(2)}, checkpoint_path)
    source = tmp_path / "source_integrity.json"
    _source(source)
    log = tmp_path / "training.log"
    log.write_text(
        "Training complete in 1m; best program-weighted val MAPE 10.0000\n"
        "Best checkpoint: work/best_lstm.pt\n"
    )
    _write_checksums(tmp_path)
    result = audit_checkpoint(
        tmp_path, history_path, checkpoint_path, source, "lstm", 2026, log,
    )
    assert result["selected_epoch"] == 12
    assert result["checkpoint_metadata"]["embedded_epoch_metadata"] is False


def test_orderless_checkpoint_must_disable_positional_encoding(tmp_path):
    history = _history([10.0] * 20)
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(history))
    checkpoint_path = tmp_path / "best_transformer.pt"
    torch.save({
        "model_state_dict": {"weight": torch.ones(2)},
        "context_mean": torch.zeros(4),
        "context_std": torch.ones(4),
        "epoch": 1,
        "valid_mape": 10.0,
        "model_config": {"use_positional_encoding": True},
    }, checkpoint_path)
    source = tmp_path / "source_integrity.json"
    _source(source)
    with pytest.raises(ValueError, match="positional-encoding"):
        audit_checkpoint(
            tmp_path, history_path, checkpoint_path, source,
            "orderless_transformer", 42,
        )

def test_embedded_source_hashes_must_match_immutable_reference(tmp_path):
    history = _history([10.0] * 20)
    history_path = tmp_path / "history.json"
    history_path.write_text(json.dumps(history))
    checkpoint_path = tmp_path / "best_transformer.pt"
    torch.save({
        "model_state_dict": {"weight": torch.ones(2)},
        "context_mean": torch.zeros(4),
        "context_std": torch.ones(4),
        "epoch": 1,
        "valid_mape": 10.0,
        "model_config": {"use_positional_encoding": False},
    }, checkpoint_path)
    source = tmp_path / "immutable_reference.json"
    _source(source)
    embedded = json.loads(source.read_text())
    embedded["sha256"] = {"train.jsonl.gz": "0" * 64}
    (tmp_path / "source_integrity.json").write_text(json.dumps(embedded))
    with pytest.raises(ValueError, match="source hashes"):
        audit_checkpoint(
            tmp_path, history_path, checkpoint_path, source,
            "orderless_transformer", 42,
        )


def test_checksum_audit_rejects_missing_manifest(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    with pytest.raises(FileNotFoundError, match="required checksum manifest"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_rejects_empty_manifest(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    (tmp_path / "SHA256SUMS").write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_rejects_incomplete_file_coverage(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    (tmp_path / "history.json").write_text("{}")
    _write_checksums(tmp_path, include={"checkpoint.bin"})
    with pytest.raises(ValueError, match="does not cover every artifact file"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_rejects_duplicate_manifest_entries(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    _write_checksums(tmp_path)
    manifest = (tmp_path / "SHA256SUMS").read_text()
    (tmp_path / "SHA256SUMS").write_text(manifest + manifest)
    with pytest.raises(ValueError, match="Duplicate checksum manifest entry"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_rejects_checksum_mismatch(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    _write_checksums(tmp_path)
    (tmp_path / "checkpoint.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_rejects_unsafe_paths(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  ../checkpoint.bin\n")
    with pytest.raises(ValueError, match="Unsafe checksum path"):
        _audit_internal_checksums(tmp_path)


def test_checksum_audit_reports_complete_coverage(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "history.json").write_text("{}")
    _write_checksums(tmp_path)
    result = _audit_internal_checksums(tmp_path)
    assert result["valid"] is True
    assert result["checked_files"] == 2
    assert result["covered_files"] == 2
    assert result["uncovered_files"] == 0


def test_checksum_audit_reports_but_does_not_trust_self_entry(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    _write_checksums(tmp_path)
    manifest = (tmp_path / "SHA256SUMS").read_text()
    (tmp_path / "SHA256SUMS").write_text(
        manifest + "0" * 64 + "  results/checkpoint_run/SHA256SUMS\n"
    )
    result = _audit_internal_checksums(tmp_path)
    assert result["self_entry_present"] is True
    assert result["checked_files"] == 1


def test_checksum_audit_resolves_archive_root_prefix_stripping(tmp_path):
    (tmp_path / "checkpoint.bin").write_bytes(b"checkpoint")
    import hashlib

    digest = hashlib.sha256(b"checkpoint").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(
        f"{digest}  results/checkpoint_run/checkpoint.bin\n"
    )
    result = _audit_internal_checksums(tmp_path)
    assert result["checked_files"] == 1


def test_checksum_audit_rejects_ambiguous_suffix_resolution(tmp_path):
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    (tmp_path / "left" / "checkpoint.bin").write_bytes(b"one")
    (tmp_path / "right" / "checkpoint.bin").write_bytes(b"two")
    (tmp_path / "SHA256SUMS").write_text(
        "0" * 64 + "  results/checkpoint_run/checkpoint.bin\n"
    )
    with pytest.raises(ValueError, match="resolve to exactly one artifact file"):
        _audit_internal_checksums(tmp_path)


def test_legacy_source_integrity_schema_matches_immutable_reference(tmp_path):
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    history_path = artifact_dir / "history.json"
    history_path.write_text(json.dumps(_history([10.0] * 20)))
    checkpoint_path = artifact_dir / "best_transformer.pt"
    torch.save({
        "model_state_dict": {"weight": torch.ones(2)},
        "context_mean": torch.zeros(4),
        "context_std": torch.ones(4),
        "epoch": 1,
        "valid_mape": 10.0,
        "model_config": {"use_positional_encoding": False},
    }, checkpoint_path)

    required_hashes = {
        "data/processed/looperset_train_common_seed42.jsonl.gz": "1" * 64,
        "data/processed/looperset_validation_tune_common_seed42.jsonl.gz": "2" * 64,
        "data/processed/looperset_validation_test_common_seed42.jsonl.gz": "3" * 64,
        "data/processed/validation_split_seed314159.json": "4" * 64,
    }
    reference = {
        "dataset_revision": "d97fc54",
        "seed": 42,
        "decompressed_lines": {
            "looperset_train_common_seed42.jsonl.gz": 5000,
            "looperset_validation_tune_common_seed42.jsonl.gz": 500,
            "looperset_validation_test_common_seed42.jsonl.gz": 500,
        },
        "sha256": {
            **required_hashes,
            "runs/matched_seed42_5000_1000/experiment_metadata.json": "5" * 64,
        },
    }
    reference_path = tmp_path / "immutable_reference.json"
    reference_path.write_text(json.dumps(reference))
    embedded = {
        "dataset_revision": "d97fc54",
        "train_candidates": 5000,
        "tuning_programs": 500,
        "test_programs": 500,
        "seed": 42,
        "device": "cpu",
        "sha256": required_hashes,
    }
    (artifact_dir / "source_integrity.json").write_text(json.dumps(embedded))
    _write_checksums(artifact_dir)

    result = audit_checkpoint(
        artifact_dir, history_path, checkpoint_path, reference_path,
        "orderless_transformer", 42,
    )
    assert result["selected_epoch"] == 1
    assert result["internal_checksums"]["covered_files"] == 3
