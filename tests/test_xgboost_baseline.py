import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts import train_xgboost_baseline as baseline
from scripts.train_xgboost_baseline import (
    FEATURE_NAMES,
    TRANSFORM_TYPES,
    calculate_metrics,
    extract_features,
    load_split,
    program_weighted_mape,
    program_weights,
    train_one_seed,
)


def _program():
    return {
        "program_annotation": {
            "iterators": ["i", "j"],
            "computations": ["C0", "C1"],
            "buffers": {"buffers_info": ["A", "B"]},
            "memory_size": 4096,
        }
    }


def test_feature_vector_has_stable_finite_schema():
    program = _program()
    schedule = {
        "transformations_list": [
            {
                "type": "tiling",
                "loop_levels": [0, 1],
                "parameters": [32, 4],
                "computations": ["C0", "C1"],
            },
            {
                "type": "parallelization",
                "loop_levels": [0],
                "parameters": [1],
                "computations": ["C0"],
            },
        ]
    }
    features = extract_features(program, schedule)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(features).all()
    assert len(TRANSFORM_TYPES) == 8
    assert len(FEATURE_NAMES) == 252


def test_features_are_invariant_to_transformation_order():
    program = _program()
    first = {
        "type": "tiling",
        "loop_levels": [0, 1],
        "parameters": [32, 4],
        "computations": ["C0"],
    }
    second = {
        "type": "parallelization",
        "loop_levels": [0],
        "parameters": [1],
        "computations": ["C0", "C1"],
    }
    forward = {"transformations_list": [first, second]}
    reverse = {"transformations_list": [second, first]}
    np.testing.assert_allclose(
        extract_features(program, forward),
        extract_features(program, reverse),
    )


def test_empty_identity_schedule_has_zero_transformation_features():
    features = extract_features(_program(), {"transformations_list": []})
    assert features.shape == (len(FEATURE_NAMES),)
    assert features[4] == 0
    assert features[5] == 0


def test_program_weights_give_each_program_equal_total_weight():
    frame = pd.DataFrame({"program_name": ["p1", "p1", "p2", "p2", "p2", "p3"]})
    weights = program_weights(frame)
    totals = pd.Series(weights).groupby(frame["program_name"]).sum()
    np.testing.assert_allclose(totals.to_numpy(), np.ones(3))
    np.testing.assert_allclose(weights, [0.5, 0.5, 1 / 3, 1 / 3, 1 / 3, 1.0])


def test_program_weighted_mape_uses_inverse_schedule_count_weights():
    labels = np.log(np.asarray([2.0, 1.0, 3.0, 2.0], dtype=np.float32))
    weights = np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    matrix = xgb.DMatrix(
        np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32),
        label=labels,
        weight=weights,
        feature_names=FEATURE_NAMES,
    )
    predicted_log = np.log(np.asarray([1.0, 2.0, 3.0, 2.0], dtype=np.float32))
    name, value = program_weighted_mape(predicted_log, matrix)
    assert name == "program_mape"
    assert value == pytest.approx(37.499, abs=0.01)


def test_load_split_uses_initial_over_execution_time_target(tmp_path):
    path = tmp_path / "tiny.jsonl.gz"
    program = _program()
    program.update({
        "program_name": "p1",
        "initial_execution_time": 2.0,
        "schedules_list": [
            {"transformations_list": [], "execution_times": [1.0]},
            {
                "transformations_list": [{
                    "type": "tiling", "loop_levels": [0, 1],
                    "parameters": [2, 2], "computations": ["C0"],
                }],
                "execution_times": [2.0],
            },
        ],
    })
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(program) + "\n")
    features, frame = load_split(path)
    assert features.shape == (2, len(FEATURE_NAMES))
    np.testing.assert_allclose(frame["speedup"], [2.0, 1.0])
    assert frame["program_name"].tolist() == ["p1", "p1"]


def test_metrics_are_aggregated_per_program_and_report_selection_regret():
    frame = pd.DataFrame({
        "program_name": ["p1", "p1", "p2", "p2"],
        "speedup": [2.0, 1.0, 3.0, 2.0],
        "execution_time": [1.0, 2.0, 1.0, 1.5],
        "prediction": [1.0, 2.0, 3.0, 2.0],
        "ape": [50.0, 100.0, 0.0, 0.0],
    })
    summary, per_program = calculate_metrics(frame)
    assert len(per_program) == 2
    assert summary["MAPE"] == pytest.approx(37.5)
    assert summary["Top-1 optimal (%)"] == pytest.approx(50.0)
    assert summary["Mean regret (%)"] == pytest.approx(50.0)
    assert summary["Median regret (%)"] == pytest.approx(50.0)
    assert summary["P90 regret (%)"] == pytest.approx(90.0)


def test_early_stopping_receives_tuning_data_only(monkeypatch, tmp_path):
    captured = {}

    class DummyBooster:
        best_iteration = 2
        best_score = "12.5"

        def predict(self, matrix, iteration_range):
            return np.log(np.asarray([1.0, 2.0, 3.0, 2.0], dtype=np.float32))

        def save_model(self, path):
            Path(path).write_text("dummy model")

    def fake_train(params, dtrain, num_boost_round, evals, custom_metric,
                   maximize, early_stopping_rounds, evals_result, verbose_eval):
        captured["eval_names"] = [name for _, name in evals]
        evals_result["tuning"] = {"program_mape": [20.0, 15.0, 12.5]}
        return DummyBooster()

    monkeypatch.setattr(baseline.xgb, "train", fake_train)
    X = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32)
    frame = pd.DataFrame({
        "program_name": ["p1", "p1", "p2", "p2"],
        "speedup": [2.0, 1.0, 3.0, 2.0],
        "execution_time": [1.0, 2.0, 1.0, 1.5],
    })
    report = train_one_seed(
        X, frame, X, frame, X, frame,
        seed=15, output_dir=tmp_path, rounds=10, patience=3,
    )
    assert captured["eval_names"] == ["tuning"]
    assert report["best_iteration"] == 2
    assert report["round_cap_reached"] is False
    assert (tmp_path / "seed15" / "xgboost_model.json").is_file()
    tuning_history = json.loads((tmp_path / "seed15" / "tuning_history.json").read_text())
    assert tuning_history["selection_split"] == "tuning"
    assert tuning_history["program_mape_by_iteration"] == [20.0, 15.0, 12.5]


import pytest
