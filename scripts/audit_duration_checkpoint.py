#!/usr/bin/env python3
"""Audit a staged 20-epoch checkpoint against its tuning history and provenance."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

import numpy as np
import torch


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_history(path):
    history = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(history, list) or len(history) != 20:
        raise ValueError("Expected exactly 20 epoch-history records")
    epochs = [row.get("epoch") for row in history]
    if epochs != list(range(1, 21)):
        raise ValueError(f"Expected epochs 1..20, got {epochs}")
    for row in history:
        value = row.get("valid_program_mape")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Every epoch must have finite nonnegative valid_program_mape")
    return history


def _audit_internal_checksums(artifact_dir):
    """Fail closed unless SHA256SUMS covers every regular artifact file exactly once."""
    root = Path(artifact_dir).resolve()
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Artifact is missing required checksum manifest: {sums_path}")
    if sums_path.is_symlink():
        raise ValueError("Checksum manifest must not be a symlink")

    entries = {}
    self_entry = False
    for line_number, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})[ \t]+[*]?(.+?)", line)
        if match is None:
            raise ValueError(f"Malformed SHA256SUMS entry on line {line_number}")
        expected, raw_path = match.groups()
        raw_path = raw_path.strip()
        relative = PurePosixPath(raw_path.replace("\\", "/"))
        if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
            raise ValueError(f"Unsafe checksum path on line {line_number}: {raw_path}")
        if relative.name == "SHA256SUMS":
            if self_entry:
                raise ValueError("Duplicate SHA256SUMS self-checksum entry")
            self_entry = True
            continue
        key = relative.as_posix()
        if key in entries:
            raise ValueError(f"Duplicate checksum manifest entry: {key}")
        entries[key] = expected.lower()

    if not entries:
        raise ValueError("Checksum manifest is empty")

    artifact_files = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Artifact contains an unsupported symlink: {path.relative_to(root)}")
        if path.is_file() and path != sums_path:
            artifact_files.append(path)

    resolved = {}
    for relative, expected in entries.items():
        exact = root / Path(*PurePosixPath(relative).parts)
        if exact.is_file():
            candidate = exact.resolve()
            if root not in candidate.parents:
                raise ValueError(f"Checksum path escapes artifact directory: {relative}")
            matches = [candidate]
        else:
            parts = PurePosixPath(relative).parts
            suffixes = [parts[index:] for index in range(len(parts))]
            matches = [
                path.resolve() for path in artifact_files
                if tuple(path.relative_to(root).parts) in suffixes
            ]
        if len(matches) != 1:
            raise ValueError(
                f"Checksum path must resolve to exactly one artifact file: "
                f"{relative} (matches={len(matches)})"
            )
        path = matches[0]
        if path in resolved:
            raise ValueError(f"Multiple checksum entries resolve to the same file: {relative}")
        resolved[path] = relative
        if _sha256(path) != expected:
            raise ValueError(f"Checksum mismatch for {path.relative_to(root)}")

    uncovered = sorted(
        path.relative_to(root).as_posix()
        for path in artifact_files
        if path.resolve() not in resolved
    )
    if uncovered:
        raise ValueError(
            "Checksum manifest does not cover every artifact file; "
            f"uncovered={uncovered[:10]}, total={len(uncovered)}"
        )
    if len(resolved) != len(artifact_files):
        raise ValueError(
            f"Checksum coverage mismatch: checked={len(resolved)}, "
            f"artifact_files={len(artifact_files)}"
        )
    return {
        "present": True,
        "valid": True,
        "self_entry_present": self_entry,
        "checked_files": len(resolved),
        "covered_files": len(resolved),
        "uncovered_files": 0,
        "manifest_sha256": _sha256(sums_path),
    }


def _source_split_counts(source):
    """Normalize current and legacy provenance schemas to the same split-count map."""
    counts = source.get("decompressed_lines")
    if counts is None:
        counts = {
            "looperset_train_common_seed42.jsonl.gz": source.get("train_candidates"),
            "looperset_validation_tune_common_seed42.jsonl.gz": source.get("tuning_programs"),
            "looperset_validation_test_common_seed42.jsonl.gz": source.get("test_programs"),
        }
    return counts


def _audit_source_integrity(path):
    source_path = Path(path)
    if not source_path.is_file():
        raise ValueError(f"Missing source_integrity.json: {source_path}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("dataset_revision") != "d97fc54":
        raise ValueError("Unexpected source dataset revision")
    counts = _source_split_counts(source)
    expected = {
        "looperset_train_common_seed42.jsonl.gz": 5000,
        "looperset_validation_tune_common_seed42.jsonl.gz": 500,
        "looperset_validation_test_common_seed42.jsonl.gz": 500,
    }
    if counts != expected:
        raise ValueError(f"Unexpected source split counts: {counts}")
    if source.get("seed", source.get("dataset_sampling_seed")) != 42:
        raise ValueError("Source data sampling seed is not 42")
    return {
        "dataset_revision": source["dataset_revision"],
        "dataset_sampling_seed": 42,
        "decompressed_lines": counts,
        "sha256": source.get("sha256", {}),
    }


def audit_checkpoint(artifact_dir, history_path, checkpoint_path, source_integrity_path,
                     architecture, model_seed, training_log=None):
    artifact_dir = Path(artifact_dir)
    history_path = Path(history_path)
    checkpoint_path = Path(checkpoint_path)
    history = _load_history(history_path)
    values = [float(row["valid_program_mape"]) for row in history]
    minimum = min(values)

    if architecture == "lstm":
        # The LSTM training loop saves on <=, so the last epoch tied for the minimum wins.
        selected = max(i for i, value in enumerate(values) if value == minimum)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not checkpoint:
            raise ValueError("LSTM checkpoint must be a nonempty state_dict")
        if not all(torch.is_tensor(value) for value in checkpoint.values()):
            raise ValueError("LSTM checkpoint contains non-tensor state")
        if not all(torch.isfinite(value).all().item() for value in checkpoint.values()):
            raise ValueError("LSTM checkpoint contains non-finite tensor values")
        if "best_valid_program_mape" not in history[-1]:
            raise ValueError("LSTM history is missing cumulative best-validation metadata")
        if not math.isclose(float(history[-1]["best_valid_program_mape"]), minimum, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError("LSTM cumulative best MAPE does not match epoch history")
        if training_log is None or not Path(training_log).is_file():
            raise ValueError("LSTM audit requires the preserved training log")
        log_text = Path(training_log).read_text(encoding="utf-8", errors="replace")
        if "Training complete" not in log_text or "Best checkpoint:" not in log_text:
            raise ValueError("LSTM training log lacks completion/checkpoint markers")
        logged_best = re.search(
            r"best program-weighted val MAPE\\s+([0-9]+(?:\\.[0-9]+)?)",
            log_text,
        )
        if logged_best is None or not math.isclose(
            float(logged_best.group(1)), minimum, rel_tol=1e-7, abs_tol=1e-5
        ):
            raise ValueError("LSTM training-log best MAPE does not match tuning history")
        logged_checkpoint = re.search(r"^Best checkpoint:\\s*(.+)$", log_text, re.MULTILINE)
        if logged_checkpoint is None or Path(logged_checkpoint.group(1).strip()).name != checkpoint_path.name:
            raise ValueError("LSTM training-log checkpoint path does not match audited checkpoint")
        checkpoint_metadata = {
            "embedded_epoch_metadata": False,
            "selected_epoch_inferred_from_history_and_training_loop": selected + 1,
            "state_dict_tensor_count": len(checkpoint),
        }
    elif architecture in ("ordered_transformer", "orderless_transformer"):
        selected = min(range(len(values)), key=lambda i: values[i])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("Transformer checkpoint must be a metadata dictionary")
        required = {"model_state_dict", "context_mean", "context_std", "epoch", "valid_mape", "model_config"}
        missing = required - set(checkpoint)
        if missing:
            raise ValueError(f"Transformer checkpoint metadata missing: {sorted(missing)}")
        if int(checkpoint["epoch"]) != selected + 1:
            raise ValueError("Embedded checkpoint epoch does not match tuning-history selection")
        if not math.isclose(float(checkpoint["valid_mape"]), minimum, rel_tol=1e-6, abs_tol=1e-5):
            raise ValueError("Embedded checkpoint tuning MAPE does not match history")
        expected_positional = architecture == "ordered_transformer"
        actual_positional = checkpoint["model_config"].get("use_positional_encoding")
        if actual_positional is not expected_positional:
            raise ValueError("Checkpoint positional-encoding setting does not match architecture")
        for key in ("context_mean", "context_std"):
            values_array = np.asarray(checkpoint[key])
            if values_array.shape != (4,) or not np.isfinite(values_array).all():
                raise ValueError(f"Invalid Transformer checkpoint {key}")
        state = checkpoint["model_state_dict"]
        if not isinstance(state, dict) or not state:
            raise ValueError("Transformer checkpoint model_state_dict is empty")
        if not all(torch.is_tensor(value) and torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError("Transformer checkpoint contains invalid model tensors")
        checkpoint_metadata = {
            "embedded_epoch_metadata": True,
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_valid_mape": float(checkpoint["valid_mape"]),
            "use_positional_encoding": actual_positional,
            "model_tensor_count": len(state),
        }
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    source = _audit_source_integrity(source_integrity_path)
    embedded_source_path = artifact_dir / "source_integrity.json"
    if embedded_source_path.is_file():
        embedded_source = json.loads(embedded_source_path.read_text(encoding="utf-8"))
        embedded_hashes = embedded_source.get("sha256")
        reference_hashes = source.get("sha256")
        if not isinstance(embedded_hashes, dict) or not embedded_hashes:
            raise ValueError("Artifact source hashes are missing or empty")
        if not isinstance(reference_hashes, dict) or not reference_hashes:
            raise ValueError("Immutable source hashes are missing or empty")
        required_source_files = {
            "data/processed/looperset_train_common_seed42.jsonl.gz",
            "data/processed/looperset_validation_tune_common_seed42.jsonl.gz",
            "data/processed/looperset_validation_test_common_seed42.jsonl.gz",
            "data/processed/validation_split_seed314159.json",
        }
        if not required_source_files.issubset(embedded_hashes):
            missing = sorted(required_source_files - set(embedded_hashes))
            raise ValueError(f"Artifact source hashes omit required immutable files: {missing}")
        for relative, digest in embedded_hashes.items():
            if reference_hashes.get(relative) != digest:
                raise ValueError(
                    f"Artifact source hashes do not match immutable source artifact: {relative}"
                )
        if _source_split_counts(embedded_source) != _source_split_counts(source):
            raise ValueError("Artifact source split counts do not match the immutable source artifact")
        if embedded_source.get("device") != "cpu":
            raise ValueError("Artifact source metadata does not confirm CPU execution")
    checksums = _audit_internal_checksums(artifact_dir)
    return {
        "architecture": architecture,
        "model_seed": int(model_seed),
        "dataset_sampling_seed": 42,
        "dataset_revision": "d97fc54",
        "epochs": 20,
        "selected_epoch": selected + 1,
        "best_tuning_program_mape": minimum,
        "history_sha256": _sha256(history_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "source_integrity": source,
        "internal_checksums": checksums,
        "checkpoint_metadata": checkpoint_metadata,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-integrity", required=True)
    parser.add_argument("--architecture", required=True,
                        choices=["lstm", "ordered_transformer", "orderless_transformer"])
    parser.add_argument("--model-seed", required=True, type=int, choices=[42, 2026, 15])
    parser.add_argument("--training-log")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = audit_checkpoint(
        args.artifact_dir, args.history, args.checkpoint, args.source_integrity,
        args.architecture, args.model_seed, args.training_log,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
