import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

from looper_cost_model.model import LOOPerCostModel as TrainingModel


ROOT = Path(__file__).resolve().parents[1]
INTERFACE_DIR = ROOT / "looper_search_interface"
FIXTURE = ROOT / "tests" / "fixtures" / "search_interface_smoke.json"


def _interface_model_class():
    sys.path.insert(0, str(INTERFACE_DIR))
    from model import LOOPerCostModel as InterfaceModel
    return InterfaceModel


def test_interface_model_state_dict_matches_training_model():
    InterfaceModel = _interface_model_class()
    training_model = TrainingModel(
        input_size=846,
        comp_embed_layer_sizes=[600, 350, 200, 180],
        drops=[0.05, 0.05, 0.05, 0.05],
        loops_tensor_size=8,
    )
    interface_model = InterfaceModel(
        input_size=846,
        comp_embed_layer_sizes=[600, 350, 200, 180],
        drops=[0.05, 0.05, 0.05, 0.05],
        loops_tensor_size=8,
    )
    training_state = training_model.state_dict()
    interface_state = interface_model.state_dict()
    assert training_state.keys() == interface_state.keys()
    assert {
        key: tuple(value.shape) for key, value in training_state.items()
    } == {
        key: tuple(value.shape) for key, value in interface_state.items()
    }
    interface_model.load_state_dict(training_state, strict=True)


def test_search_interface_three_line_protocol_smoke(tmp_path):
    InterfaceModel = _interface_model_class()
    model = InterfaceModel(
        input_size=846,
        comp_embed_layer_sizes=[600, 350, 200, 180],
        drops=[0.05, 0.05, 0.05, 0.05],
        loops_tensor_size=8,
    )
    checkpoint = tmp_path / "smoke_checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    payload = "\n".join(
        json.dumps(fixture[key], separators=(",", ":"))
        for key in ("program_json", "no_sched_json", "schedule_json")
    ) + "\n"
    env = os.environ.copy()
    env.update({
        "MODEL_WEIGHTS_PATH": str(checkpoint),
        "TIRAMISU_ROOT": str(tmp_path),
        "LOOPER_TORCH_THREADS": "1",
        "LOOPER_REPRESENTATION_CACHE_SIZE": "2",
        "PYTHONPATH": str(INTERFACE_DIR) + os.pathsep + env.get("PYTHONPATH", ""),
    })
    completed = subprocess.run(
        [sys.executable, str(INTERFACE_DIR / "main.py")],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
        check=True,
    )
    output_lines = completed.stdout.strip().splitlines()
    assert len(output_lines) == 1
    prediction = float(output_lines[0])
    assert math.isfinite(prediction)
