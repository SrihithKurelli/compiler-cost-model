import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_duration_evaluation import (
    LABELS,
    PRIMARY,
    _holm_adjust,
    _load_expected_schedule_keys,
    _summary_from_program_metrics,
    _validate_program_identity,
    _validate_schedule_identity,
)


def test_primary_duration_matrix_has_all_nine_architecture_seed_pairs():
    pairs = {(architecture, seed) for architecture, seed, *_ in PRIMARY}
    assert len(pairs) == 9
    assert {seed for _, seed in pairs} == {42, 2026, 15}
    assert {architecture for architecture, _ in pairs} == {
        "lstm", "ordered_transformer", "orderless_transformer"
    }


def test_program_metric_summary_uses_program_level_rows_and_bootstrap(tmp_path):
    count = 500
    frame = pd.DataFrame({
        "program_name": [f"p{i}" for i in range(count)],
        "mape": np.linspace(1.0, 10.0, count),
        "spearman": np.linspace(0.1, 0.9, count),
        "ndcg": np.linspace(0.2, 0.95, count),
        "ndcg_at_5": np.linspace(0.1, 0.8, count),
        "ndcg_at_1": np.linspace(0.05, 0.7, count),
        "top1_optimal": np.asarray([i % 2 for i in range(count)], dtype=float),
        "regret_percent": np.linspace(0.0, 100.0, count),
    })
    path = tmp_path / "metrics.csv"
    frame.to_csv(path, index=False)

    summary, intervals, returned = _summary_from_program_metrics(path, n_bootstrap=50)
    assert summary["programs"] == 500
    assert summary["MAPE"] == pytest.approx(frame["mape"].mean())
    assert summary["Top-1 optimal (%)"] == 50.0
    assert len(returned) == 500
    assert len(intervals["MAPE"]) == 2
    assert len(intervals["Median regret (%)"]) == 2
    assert len(intervals["P90 regret (%)"]) == 2


def test_holm_adjustment_is_monotone_and_bounded(tmp_path):
    reports = {}
    pairs = []
    for i, p_value in enumerate([0.01, 0.04, 0.03, 0.2, 0.005, 0.08]):
        path = tmp_path / f"pair{i}.json"
        report = {
            "metrics": {
                metric: {"wilcoxon_signed_rank_p": p_value}
                for metric in (
                    "mape", "spearman", "ndcg", "ndcg_at_5",
                    "ndcg_at_1", "top1_optimal", "regret_percent",
                )
            }
        }
        path.write_text(json.dumps(report))
        pairs.append((str(path), report))
    reports[42] = pairs

    _holm_adjust(reports)
    adjusted = [
        report["metrics"]["mape"]["wilcoxon_signed_rank_p_holm"]
        for _, report in pairs
    ]
    assert all(0.0 <= value <= 1.0 for value in adjusted)
    ordered = sorted(
        (report["metrics"]["mape"]["wilcoxon_signed_rank_p"],
         report["metrics"]["mape"]["wilcoxon_signed_rank_p_holm"])
        for _, report in pairs
    )
    assert [value[1] for value in ordered] == sorted(value[1] for value in ordered)



def test_schedule_identity_validator_requires_exact_keys_and_rejects_duplicates(tmp_path):
    expected = {("program_a", 0), ("program_a", 1), ("program_b", 0)}
    path = tmp_path / "predictions.csv"
    pd.DataFrame({
        "program_name": ["program_a", "program_a", "program_b"],
        "schedule_index": [0, 1, 0],
        "prediction": [1.0, 2.0, 3.0],
    }).to_csv(path, index=False)
    assert _validate_schedule_identity(path, expected, "test model") == 3

    pd.DataFrame({
        "program_name": ["program_a", "program_a", "program_b"],
        "schedule_index": [0, 0, 0],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate schedule identities"):
        _validate_schedule_identity(path, expected, "test model")


def test_schedule_identity_validator_rejects_same_count_wrong_schedule(tmp_path):
    expected = {("program_a", 0), ("program_a", 1), ("program_b", 0)}
    path = tmp_path / "predictions.csv"
    pd.DataFrame({
        "program_name": ["program_a", "program_a", "program_b"],
        "schedule_index": [0, 2, 0],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="schedule identities differ"):
        _validate_schedule_identity(path, expected, "test model")


def test_load_expected_schedule_keys_from_frozen_jsonl_gz(tmp_path):
    import gzip

    path = tmp_path / "test.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for program_index in range(500):
            schedule_count = 365 if program_index == 499 else 115
            stream.write(json.dumps({
                "program_name": f"program_{program_index}",
                "schedules_list": [{"id": 0}] * schedule_count,
            }) + "\n")
    keys = _load_expected_schedule_keys(path)
    assert len(keys) == 57750
    assert ("program_0", 0) in keys
    assert ("program_499", 364) in keys



def test_program_identity_validator_rejects_same_count_wrong_programs():
    frame = pd.DataFrame({"program_name": ["program_a", "program_b"]})
    assert _validate_program_identity(
        frame, {"program_a", "program_b"}, "test model"
    ) == 2
    with pytest.raises(ValueError, match="program identities differ"):
        _validate_program_identity(
            frame, {"program_a", "program_c"}, "test model"
        )
