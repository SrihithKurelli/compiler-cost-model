#!/usr/bin/env python3
"""Audit frozen duration checkpoints, evaluate the exposed holdout, and compare models."""
import argparse
import gzip
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts.audit_duration_checkpoint import _audit_internal_checksums, audit_checkpoint
    from scripts.compare_paired_metrics import METRICS, paired_comparison
except ModuleNotFoundError as exc:
    # Direct execution (`python scripts/run_duration_evaluation.py`) puts the
    # scripts directory, not the repository root, at sys.path[0].
    if exc.name != "scripts":
        raise
    from audit_duration_checkpoint import _audit_internal_checksums, audit_checkpoint
    from compare_paired_metrics import METRICS, paired_comparison


PRIMARY = [
    ("ordered_transformer", 42, "source",
     "runs/matched_seed42_5000_1000/transformer/history.json",
     "runs/matched_seed42_5000_1000/transformer/best_transformer.pt", None),
    ("lstm", 42, "lstm-seed42", "history.json",
     "checkpoint/best_model_matched_lstm_seed42_duration20.pt", "training.log"),
    ("orderless_transformer", 42, "orderless-seed42", "model/history.json",
     "model/best_transformer.pt", None),
    ("lstm", 2026, "lstm-seed2026", "history.json",
     "checkpoint/best_model_matched_lstm_seed2026_duration20.pt", "training.log"),
    ("ordered_transformer", 15, "ordered-seed15", "model/history.json",
     "model/best_transformer.pt", None),
    ("ordered_transformer", 2026, "ordered-seed2026", "model/history.json",
     "model/best_transformer.pt", None),
    ("orderless_transformer", 15, "orderless-seed15", "model/history.json",
     "model/best_transformer.pt", None),
    ("orderless_transformer", 2026, "orderless-seed2026", "model/history.json",
     "model/best_transformer.pt", None),
    ("lstm", 15, "lstm-seed15", "history.json",
     "checkpoint/best_model_matched_lstm_seed15_duration20.pt", "training.log"),
]

LABELS = {
    "ordered_transformer": "Ordered Transformer",
    "orderless_transformer": "Orderless Transformer",
    "lstm": "Recursive LSTM",
    "xgboost": "XGBoost",
}


def _load_expected_schedule_keys(test_path):
    """Load stable (program_name, schedule_index) identities from the frozen split."""
    expected = set()
    programs = set()
    with gzip.open(test_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            program = json.loads(line)
            name = str(program["program_name"])
            programs.add(name)
            for schedule_index, _ in enumerate(program["schedules_list"]):
                key = (name, int(schedule_index))
                if key in expected:
                    raise ValueError(f"Duplicate schedule identity in frozen test split: {key}")
                expected.add(key)
    if len(programs) != 500 or len(expected) != 57750:
        raise ValueError(
            "Frozen test split identity counts differ from protocol: "
            f"programs={len(programs)}, schedules={len(expected)}"
        )
    return expected


def _validate_program_identity(metrics_frame, expected_programs, model_label):
    """Require program-level metrics to cover the exact frozen test program set."""
    if "program_name" not in metrics_frame:
        raise ValueError(f"{model_label} metrics lack program_name")
    names = metrics_frame["program_name"].astype(str)
    if names.duplicated().any():
        raise ValueError(f"{model_label} metrics contain duplicate program identities")
    actual = set(names)
    if actual != expected_programs:
        missing = sorted(expected_programs - actual)[:5]
        extra = sorted(actual - expected_programs)[:5]
        raise ValueError(
            f"{model_label} program identities differ from frozen test split; "
            f"missing_examples={missing}, extra_examples={extra}, "
            f"expected={len(expected_programs)}, actual={len(actual)}"
        )
    return len(actual)


def _validate_schedule_identity(predictions_path, expected_keys, model_label):
    """Require exact schedule-level identity equality, not merely equal row counts."""
    frame = pd.read_csv(predictions_path)
    required = {"program_name", "schedule_index"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{model_label} predictions lack identity columns: {sorted(missing)}")
    indices = pd.to_numeric(frame["schedule_index"], errors="raise")
    numeric_indices = indices.to_numpy(dtype=float)
    if not np.isfinite(numeric_indices).all():
        raise ValueError(f"{model_label} predictions contain non-finite schedule indices")
    if not np.equal(numeric_indices, np.floor(numeric_indices)).all():
        raise ValueError(f"{model_label} predictions contain non-integer schedule indices")
    frame = frame[["program_name", "schedule_index"]].copy()
    frame["program_name"] = frame["program_name"].astype(str)
    frame["schedule_index"] = indices.astype(int)
    if frame.duplicated().any():
        duplicates = frame.loc[frame.duplicated(keep=False)].head(5).to_dict("records")
        raise ValueError(f"{model_label} predictions contain duplicate schedule identities: {duplicates}")
    actual = set(zip(frame["program_name"], frame["schedule_index"]))
    if actual != expected_keys:
        missing_keys = sorted(expected_keys - actual)[:5]
        extra_keys = sorted(actual - expected_keys)[:5]
        raise ValueError(
            f"{model_label} schedule identities differ from frozen test split; "
            f"missing_examples={missing_keys}, extra_examples={extra_keys}, "
            f"expected={len(expected_keys)}, actual={len(actual)}"
        )
    return len(actual)


def _summary_from_program_metrics(path, n_bootstrap=2000, seed=314159):
    frame = pd.read_csv(path)
    required = {
        "program_name", "mape", "spearman", "ndcg", "ndcg_at_5",
        "ndcg_at_1", "top1_optimal", "regret_percent",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing metric columns: {sorted(missing)}")
    if frame["program_name"].duplicated().any():
        raise ValueError(f"{path} has duplicate program identities")
    if len(frame) != 500:
        raise ValueError(f"{path} must contain exactly 500 program rows, got {len(frame)}")

    values = {
        "MAPE": frame["mape"].to_numpy(dtype=float),
        "Spearman": frame["spearman"].to_numpy(dtype=float),
        "nDCG": frame["ndcg"].to_numpy(dtype=float),
        "nDCG@5": frame["ndcg_at_5"].to_numpy(dtype=float),
        "nDCG@1": frame["ndcg_at_1"].to_numpy(dtype=float),
        "Top-1 optimal (%)": frame["top1_optimal"].to_numpy(dtype=float) * 100.0,
        "Regret (%)": frame["regret_percent"].to_numpy(dtype=float),
    }
    summary = {
        "programs": int(len(frame)),
        "MAPE": float(np.nanmean(values["MAPE"])),
        "Spearman": float(np.nanmean(values["Spearman"])),
        "Spearman_valid_programs": int(np.isfinite(values["Spearman"]).sum()),
        "nDCG": float(np.nanmean(values["nDCG"])),
        "nDCG@5": float(np.nanmean(values["nDCG@5"])),
        "nDCG@1": float(np.nanmean(values["nDCG@1"])),
        "Top-1 optimal (%)": float(np.nanmean(values["Top-1 optimal (%)"])),
        "Mean regret (%)": float(np.nanmean(values["Regret (%)"])),
        "Median regret (%)": float(np.nanmedian(values["Regret (%)"])),
        "P90 regret (%)": float(np.nanquantile(values["Regret (%)"], 0.90)),
    }
    rng = np.random.default_rng(seed)
    intervals = {}
    for metric, observations in values.items():
        observations = observations[np.isfinite(observations)]
        if not len(observations):
            intervals[metric] = None
            continue
        samples = rng.choice(observations, size=(n_bootstrap, len(observations)), replace=True)
        means = samples.mean(axis=1)
        intervals[metric] = [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ]
    regret = values["Regret (%)"]
    regret = regret[np.isfinite(regret)]
    if len(regret):
        samples = rng.choice(regret, size=(n_bootstrap, len(regret)), replace=True)
        for label, statistic in (
            ("Median regret (%)", np.median),
            ("P90 regret (%)", lambda x: np.quantile(x, 0.90)),
        ):
            estimates = np.asarray([statistic(row) for row in samples])
            intervals[label] = [
                float(np.quantile(estimates, 0.025)),
                float(np.quantile(estimates, 0.975)),
            ]
        intervals["Mean regret (%)"] = intervals["Regret (%)"]
    return summary, intervals, frame


def _run(command, log_path, env=None):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, text=True, env=env,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(
            f"Evaluation command failed ({completed.returncode}); inspect {log_path}"
        )


def _evaluate_neural(artifact_root, data_root, output_root, source_integrity, expected_schedule_keys):
    results = {}
    audits = []
    test_path = Path(data_root) / "looperset_validation_test_common_seed42.jsonl.gz"

    for architecture, model_seed, artifact_key, history_rel, checkpoint_rel, log_rel in PRIMARY:
        artifact_dir = Path(artifact_root) / artifact_key
        history = artifact_dir / history_rel
        checkpoint = artifact_dir / checkpoint_rel
        training_log = artifact_dir / log_rel if log_rel else None
        audit = audit_checkpoint(
            artifact_dir, history, checkpoint, source_integrity,
            architecture, model_seed, training_log,
        )
        audit_path = Path(output_root) / "audits" / f"{architecture}_seed{model_seed}.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        audits.append(str(audit_path))

        key = (architecture, model_seed)
        output_dir = Path(output_root) / architecture / f"seed{model_seed}"
        output_dir.mkdir(parents=True, exist_ok=True)
        if architecture == "lstm":
            analysis_dir = output_dir / "analysis"
            env = os.environ.copy()
            env["MATCHED_LSTM_ANALYSIS_DIR"] = str(analysis_dir)
            command = [
                sys.executable, "scripts/evaluate_matched_lstm.py",
                "--config", "configs/pilot_1000_20epochs.yaml",
                f"experiment.name=duration_holdout_lstm_seed{model_seed}",
                f"experiment.base_path={output_dir / 'cache'}",
                f"data.valid_file={test_path}",
                "data.batch_size=256", "data.nb_workers=4",
                "data.min_functions_per_footprint=0",
                "training.device=cpu", f"training.seed={model_seed}",
                f"eval.weights_path={checkpoint}",
            ]
            _run(command, output_dir / "evaluation.log", env=env)
            metrics_path = analysis_dir / "lstm_program_metrics.csv"
            predictions_path = analysis_dir / "lstm_predictions.csv"
        else:
            command = [
                sys.executable, "-m", "looper_cost_model.transformer.evaluate",
                "--data", str(test_path),
                "--checkpoint", str(checkpoint),
                "--output", str(output_dir),
                "--batch-size", "256",
                "--num-workers", "0",
                "--device", "cpu",
            ]
            _run(command, output_dir / "evaluation.log")
            metrics_path = output_dir / "transformer_program_metrics.csv"
            predictions_path = output_dir / "transformer_predictions.csv"

        if not metrics_path.is_file() or not predictions_path.is_file():
            raise FileNotFoundError(f"Evaluator did not produce expected outputs for {key}")
        summary, intervals, metrics_frame = _summary_from_program_metrics(
            metrics_path, seed=314159 + model_seed,
        )
        expected_programs = {name for name, _ in expected_schedule_keys}
        _validate_program_identity(
            metrics_frame, expected_programs, f"{architecture} seed {model_seed}"
        )
        prediction_rows = _validate_schedule_identity(
            predictions_path, expected_schedule_keys, f"{architecture} seed {model_seed}"
        )
        exposure = "previously_evaluated_in_5_epoch_pilot"
        if key == ("ordered_transformer", 42):
            exposure = "previously_evaluated_in_5_epoch_pilot_and_20_epoch_source_run"
        report = {
            "model": LABELS[architecture],
            "architecture": architecture,
            "model_seed": model_seed,
            "dataset_sampling_seed": 42,
            "dataset_revision": "d97fc54",
            "training_programs": 5000,
            "tuning_programs": 500,
            "heldout_test_programs": 500,
            "heldout_test_schedules": 57750,
            "schedule_identity_verified": True,
            "heldout_test_exposure": exposure,
            "checkpoint_audit": str(audit_path),
            "checkpoint_sha256": audit["checkpoint_sha256"],
            "selected_epoch": audit["selected_epoch"],
            "best_tuning_program_mape": audit["best_tuning_program_mape"],
            "metrics": summary,
            "bootstrap_95_ci": intervals,
            "program_metrics_path": str(metrics_path),
            "predictions_path": str(predictions_path),
        }
        report_path = output_dir / "summary.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        results[key] = {
            "label": LABELS[architecture],
            "metrics_path": str(metrics_path),
            "summary": report,
            "programs": set(metrics_frame["program_name"]),
        }
    return results, audits


def _audit_xgboost(xgb_root, source_integrity, output_root, expected_schedule_keys, test_path):
    try:
        from scripts.train_xgboost_baseline import FEATURE_NAMES, calculate_metrics, load_split
    except ModuleNotFoundError as exc:
        if exc.name != "scripts":
            raise
        from train_xgboost_baseline import FEATURE_NAMES, calculate_metrics, load_split

    root = Path(xgb_root)
    X_test, test_frame = load_split(test_path)
    dtest = None
    metadata = json.loads((root / "run_metadata.json").read_text())
    expected = {
        "source_run_id": 52015137615,
        "source_artifact_id": 17950658034,
        "dataset_revision": "d97fc54",
        "dataset_sampling_seed": 42,
        "validation_split_seed": 314159,
        "model_seeds": [42, 2026, 15],
        "training_programs": 5000,
        "tuning_programs": 500,
        "heldout_test_programs": 500,
        "device": "cpu",
        "xgboost": "3.2.0",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"XGBoost metadata mismatch for {key}: {metadata.get(key)}")
    source = json.loads((root / "source_integrity.json").read_text())
    if source.get("sha256") != source_integrity.get("sha256"):
        raise ValueError("XGBoost source hashes do not match immutable source artifact")
    identity = json.loads((root / "identity_manifest.json").read_text())
    if identity.get("overlap_counts") != {"train_tune": 0, "train_test": 0, "tune_test": 0}:
        raise ValueError("XGBoost identity manifest reports split overlap")
    if identity.get("dataset_revision") != "d97fc54" or identity.get("dataset_sampling_seed") != 42:
        raise ValueError("XGBoost identity manifest protocol mismatch")
    expected_counts = {"train": (5000, 629951), "tune": (500, 60367), "test": (500, 57750)}
    for split, (programs, schedules) in expected_counts.items():
        entry = identity["splits"][split]
        if entry["program_count"] != programs or entry["schedule_count"] != schedules:
            raise ValueError(f"XGBoost {split} identity manifest count mismatch")
        if entry["file_sha256"] != source_integrity["sha256"][
            "data/processed/" + {
                "train": "looperset_train_common_seed42.jsonl.gz",
                "tune": "looperset_validation_tune_common_seed42.jsonl.gz",
                "test": "looperset_validation_test_common_seed42.jsonl.gz",
            }[split]
        ]:
            raise ValueError(f"XGBoost {split} split file hash mismatch")

    checksum_audit = _audit_internal_checksums(root)

    all_seed_summary = json.loads((root / "all_seed_summary.json").read_text())
    if all_seed_summary.get("heldout_test_used_for_selection") is not False:
        raise ValueError("XGBoost held-out test must not be used for model selection")
    results = {}
    for seed in (42, 2026, 15):
        seed_dir = root / f"seed{seed}"
        summary = json.loads((seed_dir / "summary.json").read_text())
        curve = json.loads((seed_dir / "tuning_history.json").read_text())
        if summary.get("round_cap_reached") or curve.get("round_cap_reached"):
            raise ValueError(f"XGBoost seed {seed} hit the round cap; extend tuning-only training")
        if summary.get("checkpoint_selection_split") != "tuning":
            raise ValueError(f"XGBoost seed {seed} did not select on tuning only")
        if summary.get("best_iteration") != curve.get("best_iteration"):
            raise ValueError(f"XGBoost seed {seed} history/checkpoint iteration mismatch")
        curve_values = np.asarray(curve.get("program_mape_by_iteration", []), dtype=float)
        if not len(curve_values) or not np.isfinite(curve_values).all():
            raise ValueError(f"XGBoost seed {seed} tuning curve is missing or invalid")
        selected_iteration = int(summary["best_iteration"])
        if selected_iteration < 0 or selected_iteration >= len(curve_values):
            raise ValueError(f"XGBoost seed {seed} selected iteration is outside tuning curve")
        if not math.isclose(
            float(curve_values[selected_iteration]), float(np.min(curve_values)),
            rel_tol=1e-7, abs_tol=1e-6,
        ):
            raise ValueError(f"XGBoost seed {seed} selected iteration is not a tuning-curve minimum")
        if not math.isclose(
            float(summary["best_tuning_program_weighted_mape"]),
            float(curve["best_tuning_program_weighted_mape"]),
            rel_tol=1e-7, abs_tol=1e-6,
        ):
            raise ValueError(f"XGBoost seed {seed} best tuning score mismatch")
        metrics_path = seed_dir / "xgboost_program_metrics.csv"
        predictions_path = seed_dir / "xgboost_predictions.csv"
        model_path = seed_dir / "xgboost_model.json"
        if not all(path.is_file() and path.stat().st_size for path in (metrics_path, predictions_path, model_path)):
            raise FileNotFoundError(f"Missing XGBoost outputs for seed {seed}")
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(model_path)
        if booster.num_boosted_rounds() < int(summary["best_iteration"]) + 1:
            raise ValueError(f"XGBoost seed {seed} model has fewer trees than its selected iteration")
        if dtest is None:
            dtest = xgb.DMatrix(X_test, feature_names=FEATURE_NAMES)
        prediction_log = booster.predict(
            dtest, iteration_range=(0, int(summary["best_iteration"]) + 1)
        )
        recomputed = test_frame.copy()
        recomputed["prediction"] = np.exp(np.clip(prediction_log, -20, 20))
        recomputed["ape"] = (
            np.abs(recomputed["speedup"].to_numpy() - recomputed["prediction"].to_numpy())
            / (recomputed["speedup"].to_numpy() + 1e-5) * 100.0
        )
        _, recomputed_metrics = calculate_metrics(recomputed)

        archived_predictions = pd.read_csv(predictions_path)
        if len(archived_predictions) != len(recomputed):
            raise ValueError(f"XGBoost seed {seed} archived prediction row count mismatch")
        if not archived_predictions["program_name"].astype(str).equals(
            recomputed["program_name"].astype(str).reset_index(drop=True)
        ):
            raise ValueError(f"XGBoost seed {seed} archived prediction program/order mismatch")
        for column in ("speedup", "execution_time", "prediction", "ape"):
            if column not in archived_predictions or not np.allclose(
                archived_predictions[column].to_numpy(dtype=float),
                recomputed[column].to_numpy(dtype=float),
                rtol=1e-6, atol=1e-7, equal_nan=True,
            ):
                raise ValueError(f"XGBoost seed {seed} archived {column} differs from saved-model replay")

        stored_metrics = pd.read_csv(metrics_path).sort_values("program_name").reset_index(drop=True)
        recomputed_metrics = recomputed_metrics.sort_values("program_name").reset_index(drop=True)
        if not stored_metrics["program_name"].astype(str).equals(
            recomputed_metrics["program_name"].astype(str)
        ):
            raise ValueError(f"XGBoost seed {seed} stored program metrics identity mismatch")
        metric_columns = [
            "mape", "spearman", "ndcg", "ndcg_at_5", "ndcg_at_1",
            "top1_optimal", "regret_percent",
        ]
        for column in metric_columns:
            if not np.allclose(
                stored_metrics[column].to_numpy(dtype=float),
                recomputed_metrics[column].to_numpy(dtype=float),
                rtol=1e-6, atol=1e-7, equal_nan=True,
            ):
                raise ValueError(f"XGBoost seed {seed} stored {column} differs from saved-model replay")

        identity_predictions_path = (
            Path(output_root) / "xgboost" / f"seed{seed}" /
            "xgboost_predictions_with_schedule_identity.csv"
        )
        identity_predictions_path.parent.mkdir(parents=True, exist_ok=True)
        recomputed.to_csv(identity_predictions_path, index=False)
        _validate_schedule_identity(
            identity_predictions_path, expected_schedule_keys, f"XGBoost seed {seed}"
        )
        model_summary, intervals, metrics_frame = _summary_from_program_metrics(
            metrics_path, seed=271828 + seed,
        )
        report = {
            "model": LABELS["xgboost"],
            "architecture": "xgboost",
            "model_seed": seed,
            "dataset_sampling_seed": 42,
            "internal_checksums": checksum_audit,
            "heldout_test_exposure": "previously_evaluated_in_5_epoch_pilot",
            "schedule_identity_verified": True,
            "selected_iteration": summary["best_iteration"],
            "best_tuning_program_mape": summary["best_tuning_program_weighted_mape"],
            "metrics": model_summary,
            "bootstrap_95_ci": intervals,
            "program_metrics_path": str(metrics_path),
            "predictions_path": str(identity_predictions_path),
        }
        report_path = Path(output_root) / "xgboost" / f"seed{seed}" / "summary.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        results[("xgboost", seed)] = {
            "label": LABELS["xgboost"],
            "metrics_path": str(metrics_path),
            "summary": report,
            "programs": set(metrics_frame["program_name"]),
        }
    return results


def _holm_adjust(reports):
    for seed, pair_reports in reports.items():
        for metric in METRICS:
            entries = []
            for path, report in pair_reports:
                p = report["metrics"][metric]["wilcoxon_signed_rank_p"]
                entries.append((p, path, report))
            entries.sort(key=lambda item: item[0])
            previous = 0.0
            m = len(entries)
            for rank, (p, path, report) in enumerate(entries):
                adjusted = min(1.0, (m - rank) * p)
                adjusted = max(previous, adjusted)
                previous = adjusted
                report["metrics"][metric]["wilcoxon_signed_rank_p_holm"] = adjusted
            for path, report in pair_reports:
                Path(path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_all(results, output_root, n_bootstrap=2000):
    pair_reports = {}
    pair_manifest = []
    for seed in (42, 2026, 15):
        models = [(key[0], value) for key, value in results.items() if key[1] == seed]
        if len(models) != 4:
            raise ValueError(f"Expected four models for seed {seed}, got {len(models)}")
        reports = []
        for pair_index, ((a_key, a), (b_key, b)) in enumerate(itertools.combinations(models, 2)):
            if a["programs"] != b["programs"]:
                raise ValueError(f"Program identities differ for seed {seed}: {a_key} vs {b_key}")
            a_label = a["label"]
            b_label = b["label"]
            pair_dir = Path(output_root) / "paired" / f"seed{seed}" / f"{a_key}_vs_{b_key}"
            report = paired_comparison(
                a["metrics_path"], b["metrics_path"], pair_dir,
                seed=314159 + seed + pair_index,
                n_bootstrap=n_bootstrap,
                transformer_label=a_label, lstm_label=b_label,
            )
            report_path = pair_dir / "paired_comparison.json"
            reports.append((str(report_path), report))
            pair_manifest.append(str(report_path))
        pair_reports[seed] = reports
    _holm_adjust(pair_reports)
    return pair_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--source-integrity", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--xgboost-artifact-root", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    source_integrity = json.loads(Path(args.source_integrity).read_text())
    expected_schedule_keys = _load_expected_schedule_keys(
        Path(args.data_root) / "looperset_validation_test_common_seed42.jsonl.gz"
    )
    neural, audits = _evaluate_neural(
        args.artifact_root, args.data_root, output, args.source_integrity,
        expected_schedule_keys,
    )
    xgb = _audit_xgboost(
        args.xgboost_artifact_root, source_integrity, output,
        expected_schedule_keys,
        Path(args.data_root) / "looperset_validation_test_common_seed42.jsonl.gz",
    )
    combined = {**neural, **xgb}
    program_sets = [value["programs"] for value in combined.values()]
    if not program_sets or any(names != program_sets[0] for names in program_sets[1:]):
        raise ValueError("Program identities differ across models or seeds")
    pair_manifest = compare_all(combined, output, n_bootstrap=args.bootstrap_resamples)

    metric_names = [
        "MAPE", "Spearman", "nDCG", "nDCG@5", "nDCG@1",
        "Top-1 optimal (%)", "Mean regret (%)", "Median regret (%)", "P90 regret (%)",
    ]
    aggregate = {}
    for model in ("ordered_transformer", "orderless_transformer", "lstm", "xgboost"):
        per_seed = {}
        for seed in (42, 2026, 15):
            item = combined[(model, seed)]["summary"]
            per_seed[str(seed)] = item["metrics"]
        aggregate[model] = {"per_seed": per_seed, "across_seed": {}}
        for metric in metric_names:
            values = [per_seed[str(seed)][metric] for seed in (42, 2026, 15)]
            aggregate[model]["across_seed"][metric] = {
                "mean": float(np.mean(values)),
                "sample_sd": float(np.std(values, ddof=1)),
            }

    final = {
        "protocol": {
            "dataset_revision": "d97fc54",
            "dataset_sampling_seed": 42,
            "validation_split_seed": 314159,
            "training_programs": 5000,
            "tuning_programs": 500,
            "heldout_test_programs": 500,
            "heldout_test_schedules": 57750,
            "heldout_test_exposure": "previously evaluated in the 5-epoch pilot for all architectures and seeds; Ordered Transformer seed 42 also evaluated in the 20-epoch source run",
            "checkpoint_selection": "tuning program-weighted MAPE only",
            "device": "cpu",
        },
        "models": aggregate,
        "checkpoint_audits": audits,
        "paired_comparisons": pair_manifest,
        "uncertainty": "Per-model 95% program bootstrap intervals; paired 95% program bootstrap intervals; Wilcoxon signed-rank tests with Holm correction across six model pairs within each seed and metric.",
        "limitations": [
            "The fixed held-out benchmark was exposed by prior 5-epoch pilot evaluations; it is not a fresh untouched test.",
            "The Ordered Transformer seed-42 held-out result was also exposed in the original 20-epoch source run.",
            "Across-seed SD is based on only three model seeds.",
            "Duplicate same-seed duration attempts showed small tuning-score variation; primary artifacts were selected by earliest successful run chronology.",
        ],
    }
    (output / "duration_comparison_summary.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "models": list(aggregate),
        "paired_comparisons": len(pair_manifest),
        "output": str(output / "duration_comparison_summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
