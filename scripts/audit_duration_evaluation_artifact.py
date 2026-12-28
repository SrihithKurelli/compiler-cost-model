#!/usr/bin/env python3
"""Independently audit the frozen 3-seed, 4-model held-out evaluation artifact."""
import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon


SEEDS = (42, 2026, 15)
MODELS = ("ordered_transformer", "orderless_transformer", "lstm", "xgboost")
METRICS = ("mape", "spearman", "ndcg", "ndcg_at_5", "ndcg_at_1", "top1_optimal", "regret_percent")
SUMMARY_NAMES = {
    "mape": "MAPE",
    "spearman": "Spearman",
    "ndcg": "nDCG",
    "ndcg_at_5": "nDCG@5",
    "ndcg_at_1": "nDCG@1",
    "top1_optimal": "Top-1 optimal (%)",
    "regret_percent": "Mean regret (%)",
}
LABEL_TO_SUFFIX = {
    "Ordered Transformer": "ordered_transformer",
    "Orderless Transformer": "orderless_transformer",
    "Recursive LSTM": "recursive_lstm",
    "XGBoost": "xgboost",
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(zf, path):
    return json.loads(zf.read(path))


def read_csv(zf, path):
    return pd.read_csv(io.BytesIO(zf.read(path)))


def close(a, b, *, rtol=1e-10, atol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)


def bootstrap_summary(frame, seed):
    values = {
        "MAPE": frame["mape"].to_numpy(float),
        "Spearman": frame["spearman"].to_numpy(float),
        "nDCG": frame["ndcg"].to_numpy(float),
        "nDCG@5": frame["ndcg_at_5"].to_numpy(float),
        "nDCG@1": frame["ndcg_at_1"].to_numpy(float),
        "Top-1 optimal (%)": frame["top1_optimal"].to_numpy(float) * 100.0,
        "Regret (%)": frame["regret_percent"].to_numpy(float),
    }
    summary = {
        "MAPE": float(np.nanmean(values["MAPE"])),
        "Spearman": float(np.nanmean(values["Spearman"])),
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
    for name, observations in values.items():
        observations = observations[np.isfinite(observations)]
        samples = rng.choice(observations, size=(2000, len(observations)), replace=True)
        means = samples.mean(axis=1)
        intervals[name] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    regret = values["Regret (%)"]
    regret = regret[np.isfinite(regret)]
    samples = rng.choice(regret, size=(2000, len(regret)), replace=True)
    intervals["Median regret (%)"] = [
        float(np.quantile(np.median(samples, axis=1), 0.025)),
        float(np.quantile(np.median(samples, axis=1), 0.975)),
    ]
    intervals["P90 regret (%)"] = [
        float(np.quantile(np.quantile(samples, 0.90, axis=1), 0.025)),
        float(np.quantile(np.quantile(samples, 0.90, axis=1), 0.975)),
    ]
    intervals["Mean regret (%)"] = intervals["Regret (%)"]
    return summary, intervals


def metric_frame_from_pair(pair_frame, suffix):
    return pd.DataFrame({
        "program_name": pair_frame["program_name"].astype(str),
        "mape": pair_frame[f"mape_{suffix}"],
        "spearman": pair_frame[f"spearman_{suffix}"],
        "ndcg": pair_frame[f"ndcg_{suffix}"],
        "ndcg_at_5": pair_frame[f"ndcg_at_5_{suffix}"],
        "ndcg_at_1": pair_frame[f"ndcg_at_1_{suffix}"],
        "top1_optimal": pair_frame[f"top1_optimal_{suffix}"],
        "regret_percent": pair_frame[f"regret_percent_{suffix}"],
    })


def audit(archive, expected_sha256, require_scipy):
    outer = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    require(outer == expected_sha256, f"outer ZIP digest mismatch: {outer}")
    with zipfile.ZipFile(archive) as zf:
        require(zf.testzip() is None, "ZIP CRC validation failed")
        members = set(zf.namelist())
        manifest_lines = zf.read("SHA256SUMS").decode("utf-8").splitlines()
        checked = 0
        for line in manifest_lines:
            expected, name = line.split(None, 1)
            name = name.lstrip("* ").removeprefix("results/duration_comparison/")
            require(name in members, f"manifest member missing: {name}")
            hasher = hashlib.sha256()
            with zf.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            require(digest == expected, f"payload checksum mismatch: {name}")
            checked += 1
        require(checked == 138 and len(members) == 139, "unexpected artifact/manifest coverage")

        protocol = read_json(zf, "duration_comparison_summary.json")["protocol"]
        require(protocol["training_programs"] == 5000, "training program count mismatch")
        require(protocol["tuning_programs"] == 500, "tuning program count mismatch")
        require(protocol["heldout_test_programs"] == 500, "held-out program count mismatch")
        require(protocol["heldout_test_schedules"] == 57750, "held-out schedule count mismatch")
        require(protocol["device"] == "cpu", "evaluation was not CPU-only")
        require("previously evaluated" in protocol["heldout_test_exposure"], "holdout exposure disclosure missing")
        require(scipy.__version__ == "1.17.1" or not require_scipy,
                f"expected SciPy 1.17.1, found {scipy.__version__}")

        main_summary = read_json(zf, "duration_comparison_summary.json")
        prediction_sets = []
        source_manifests = []
        neural_frames = {}
        per_seed_reports = {}
        for model in MODELS:
            for seed in SEEDS:
                if model == "lstm":
                    pred_path = f"lstm/seed{seed}/analysis/lstm_predictions.csv"
                    metrics_path = f"lstm/seed{seed}/analysis/lstm_program_metrics.csv"
                elif model in ("ordered_transformer", "orderless_transformer"):
                    pred_path = f"{model}/seed{seed}/transformer_predictions.csv"
                    metrics_path = f"{model}/seed{seed}/transformer_program_metrics.csv"
                else:
                    pred_path = f"xgboost/seed{seed}/xgboost_predictions_with_schedule_identity.csv"
                    metrics_path = None
                predictions = read_csv(zf, pred_path)
                require(len(predictions) == 57750, f"{model}/{seed}: prediction row count mismatch")
                require(not predictions.duplicated(["program_name", "schedule_index"]).any(),
                        f"{model}/{seed}: duplicate schedule identities")
                keys = set(zip(predictions["program_name"].astype(str),
                               pd.to_numeric(predictions["schedule_index"], errors="raise").astype(int)))
                require(len(keys) == 57750, f"{model}/{seed}: schedule identity cardinality mismatch")
                prediction_sets.append(keys)

                if model != "xgboost":
                    frame = read_csv(zf, metrics_path)
                    require(len(frame) == 500 and frame["program_name"].nunique() == 500,
                            f"{model}/{seed}: program metric identity count mismatch")
                    neural_frames[(model, seed)] = frame
                audit_path = f"audits/{model}_seed{seed}.json"
                if model != "xgboost":
                    checkpoint_audit = read_json(zf, audit_path)
                    require(checkpoint_audit["epochs"] == 20, f"{model}/{seed}: epoch count mismatch")
                    require(checkpoint_audit["internal_checksums"]["valid"], f"{model}/{seed}: checkpoint checksums invalid")
                    require(checkpoint_audit["internal_checksums"]["uncovered_files"] == 0,
                            f"{model}/{seed}: checkpoint payload not fully covered")
                    source_manifests.append(checkpoint_audit["source_integrity"]["sha256"])
        require(all(keys == prediction_sets[0] for keys in prediction_sets),
                "the 12 model/seed prediction files do not share exact schedule identities")
        require(len(source_manifests) == 9 and all(x == source_manifests[0] for x in source_manifests),
                "neural checkpoint source manifests differ")

        # Build canonical per-program metric frames for all models. XGBoost's per-program
        # rows are present in every paired CSV; verify those copies agree across pairs.
        canonical = dict(neural_frames)
        xgb_pair_frames = {}
        pair_paths = main_summary["paired_comparisons"]
        require(len(pair_paths) == 18, "expected exactly 18 paired comparisons")
        per_seed_pair_paths = {seed: [] for seed in SEEDS}
        for raw_path in pair_paths:
            path = raw_path.removeprefix("results/duration_comparison/")
            seed = next((s for s in SEEDS if f"/seed{s}/" in path), None)
            require(seed is not None, f"cannot infer seed from paired path {path}")
            per_seed_pair_paths[seed].append(path)
        for seed in SEEDS:
            require(len(per_seed_pair_paths[seed]) == 6, f"seed {seed}: expected six pairs")
            for path in per_seed_pair_paths[seed]:
                folder = path.rsplit("/", 1)[0]
                report = read_json(zf, path)
                pair_frame = read_csv(zf, folder + "/paired_program_metrics.csv")
                require(len(pair_frame) == 500 and pair_frame["program_name"].nunique() == 500,
                        f"{path}: paired program identity count mismatch")
                for label in report["model_labels"]:
                    suffix = LABEL_TO_SUFFIX[label]
                    candidate = metric_frame_from_pair(pair_frame, suffix)
                    key = ("lstm" if suffix == "recursive_lstm" else suffix, seed)
                    if key in canonical:
                        existing = canonical[key].sort_values("program_name").reset_index(drop=True)
                        candidate = candidate.sort_values("program_name").reset_index(drop=True)
                        require(existing["program_name"].astype(str).equals(candidate["program_name"].astype(str)),
                                f"{path}: program identities disagree for {suffix}")
                        for metric in METRICS:
                            require(np.allclose(existing[metric], candidate[metric], rtol=1e-10, atol=1e-12, equal_nan=True),
                                    f"{path}: {suffix} {metric} differs from canonical metrics")
                    else:
                        canonical[key] = candidate
                    if suffix == "xgboost":
                        xgb_pair_frames[(seed, path)] = candidate

        # Verify every per-seed metric summary, per-program bootstrap, and across-seed
        # mean/sample SD. The model evaluator used distinct recorded RNG seed offsets.
        for model in MODELS:
            for seed in SEEDS:
                frame = canonical[(model, seed)]
                report = read_json(zf, f"{model}/seed{seed}/summary.json")
                rng_seed = (271828 if model == "xgboost" else 314159) + seed
                recomputed, intervals = bootstrap_summary(frame, rng_seed)
                stored = report["metrics"]
                for name, value in recomputed.items():
                    require(close(value, stored[name]), f"{model}/{seed}: summary {name} mismatch")
                    require(close(value, main_summary["models"][model]["per_seed"][str(seed)][name]),
                            f"{model}/{seed}: aggregate per-seed {name} mismatch")
                for name, ci in intervals.items():
                    stored_ci = report["bootstrap_95_ci"][name]
                    require(close(ci[0], stored_ci[0]) and close(ci[1], stored_ci[1]),
                            f"{model}/{seed}: bootstrap interval {name} mismatch")
                per_seed_reports[(model, seed)] = stored

        for model in MODELS:
            for name in ("MAPE", "Spearman", "nDCG", "nDCG@5", "nDCG@1",
                         "Top-1 optimal (%)", "Mean regret (%)", "Median regret (%)", "P90 regret (%)"):
                values = [per_seed_reports[(model, seed)][name] for seed in SEEDS]
                entry = main_summary["models"][model]["across_seed"][name]
                require(close(np.mean(values), entry["mean"]), f"{model}: across-seed mean {name} mismatch")
                require(close(np.std(values, ddof=1), entry["sample_sd"]),
                        f"{model}: across-seed sample SD {name} mismatch")

        # Recompute all 126 paired metric differences, bootstrap intervals, and
        # Wilcoxon tests; then independently verify all Holm adjustments.
        pair_reports = {seed: [] for seed in SEEDS}
        for seed in SEEDS:
            for pair_index, path in enumerate(per_seed_pair_paths[seed]):
                report = read_json(zf, path)
                folder = path.rsplit("/", 1)[0]
                frame = read_csv(zf, folder + "/paired_program_metrics.csv")
                labels = report["model_labels"]
                suffix_a, suffix_b = (LABEL_TO_SUFFIX[x] for x in labels)
                require(report["programs"] == 500 and report["bootstrap_resamples"] == 2000,
                        f"{path}: paired protocol mismatch")
                require(report["bootstrap_seed"] == 314159 + seed + pair_index,
                        f"{path}: bootstrap seed mismatch")
                rng = np.random.default_rng(314159 + seed + pair_index)
                for metric in METRICS:
                    a = frame[f"{metric}_{suffix_a}"].to_numpy(float)
                    b = frame[f"{metric}_{suffix_b}"].to_numpy(float)
                    valid = np.isfinite(a) & np.isfinite(b)
                    differences = a[valid] - b[valid]
                    entry = report["metrics"][metric]
                    require(len(differences) == 500, f"{path}: {metric} paired sample count mismatch")
                    mean_difference = float(differences.mean())
                    stored_mean = entry[f"mean_difference_{suffix_a}_minus_{suffix_b}"]
                    require(close(mean_difference, stored_mean), f"{path}: {metric} mean difference mismatch")
                    samples = rng.choice(differences, size=(2000, len(differences)), replace=True)
                    ci = np.quantile(samples.mean(axis=1), [0.025, 0.975])
                    require(close(ci[0], entry["bootstrap_95_ci"][0]) and close(ci[1], entry["bootstrap_95_ci"][1]),
                            f"{path}: {metric} paired bootstrap interval mismatch")
                    p_value = 1.0 if np.allclose(differences, 0) else float(wilcoxon(differences).pvalue)
                    p_rtol = 1e-10 if require_scipy else 3e-3
                    require(close(p_value, entry["wilcoxon_signed_rank_p"], rtol=p_rtol, atol=1e-15),
                            f"{path}: {metric} Wilcoxon p-value mismatch ({p_value} vs {entry['wilcoxon_signed_rank_p']})")
                pair_reports[seed].append(report)

        for seed, reports in pair_reports.items():
            require(len(reports) == 6, f"seed {seed}: Holm family must contain six model pairs")
            for metric in METRICS:
                entries = sorted(((r["metrics"][metric]["wilcoxon_signed_rank_p"], r)
                                  for r in reports), key=lambda item: item[0])
                previous = 0.0
                for rank, (p_value, report) in enumerate(entries):
                    adjusted = max(previous, min(1.0, (6 - rank) * p_value))
                    previous = adjusted
                    require(close(adjusted, report["metrics"][metric]["wilcoxon_signed_rank_p_holm"]),
                            f"seed {seed}: {metric} Holm adjustment mismatch")

        return {
            "status": "passed",
            "scipy_version": scipy.__version__,
            "scipy_version_match": scipy.__version__ == "1.17.1",
            "wilcoxon_relative_tolerance": 1e-10 if require_scipy else 3e-3,
            "outer_sha256": outer,
            "archive_members": len(members),
            "payload_files_checksummed": checked,
            "prediction_files": len(prediction_sets),
            "exact_schedule_identities_per_prediction_file": 57750,
            "neural_checkpoint_audits": 9,
            "paired_comparisons": 18,
            "paired_metric_tests": 126,
            "bootstrap_resamples_per_model_or_pair": 2000,
            "holm_families": 21,
            "holdout_disclosure": protocol["heldout_test_exposure"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--report", default="duration-results-audit.json")
    parser.add_argument("--allow-scipy-version-mismatch", action="store_true")
    args = parser.parse_args()
    report = audit(args.artifact, args.expected_sha256, not args.allow_scipy_version_mismatch)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
