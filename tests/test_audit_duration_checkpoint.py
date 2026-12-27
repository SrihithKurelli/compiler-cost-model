import json

import pytest
import torch

from scripts.audit_duration_checkpoint import audit_checkpoint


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


def _source(path):
    path.write_text(json.dumps({
        "dataset_revision": "d97fc54",
        "seed": 42,
        "decompressed_lines": {
            "looperset_train_common_seed42.jsonl.gz": 5000,
            "looperset_validation_tune_common_seed42.jsonl.gz": 500,
            "looperset_validation_test_common_seed42.jsonl.gz": 500,
        },
        "sha256": {},
    }))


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
    log.write_text("Training complete\nBest checkpoint: best_lstm.pt\n")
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
