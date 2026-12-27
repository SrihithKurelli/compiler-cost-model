"""Line-oriented CPU inference process used by LOOPer's schedule search."""
import json
import os
from collections import OrderedDict

import torch

from model import LOOPerCostModel
from json_to_tensor import (
    get_representation_template,
    get_schedule_representation,
    seperate_vector,
)


TIRAMISU_ROOT = os.environ.get("TIRAMISU_ROOT")
if not TIRAMISU_ROOT:
    raise SystemExit("TIRAMISU_ROOT must point to the Tiramisu installation root")

model_path = os.environ.get("MODEL_WEIGHTS_PATH")
if not model_path:
    raise SystemExit("MODEL_WEIGHTS_PATH must point to a trained checkpoint")

# This recursive model scores one schedule at a time. Excessive intra-op CPU
# parallelism adds synchronization overhead; override only after measuring.
try:
    torch.set_num_threads(int(os.environ.get("LOOPER_TORCH_THREADS", "1")))
except (ValueError, RuntimeError):
    pass

layers_sizes = list(map(int, os.environ.get("layers", "600 350 200 180").split()))
drops = list(map(float, os.environ.get("dropouts", "0.05 0.05 0.05 0.05").split()))
if not layers_sizes or any(size <= 0 for size in layers_sizes):
    raise ValueError("layers must contain positive integers")
if len(drops) < len(layers_sizes):
    raise ValueError("dropouts must contain at least one value per layer")
if any(not 0.0 <= value < 1.0 for value in drops):
    raise ValueError("dropout probabilities must be in [0, 1)")

model = LOOPerCostModel(
    input_size=846,
    comp_embed_layer_sizes=layers_sizes,
    drops=drops,
    loops_tensor_size=8,
)
# part0 checkpoints intentionally select an untrained bootstrap model.
if not (model_path.endswith("part0.pt") or model_path.endswith("part_0.pt")):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model checkpoint does not exist: {model_path}")
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)

model.to("cpu")
model.eval()

cache_limit = int(os.environ.get("LOOPER_REPRESENTATION_CACHE_SIZE", "128"))
if cache_limit < 0:
    raise ValueError("LOOPER_REPRESENTATION_CACHE_SIZE must be nonnegative")
representation_cache = OrderedDict()

# The protocol is exactly three JSON lines per candidate, followed by one
# numeric prediction line. Keep diagnostics on stderr; stdout is machine data.
with torch.no_grad():
    while True:
        try:
            prog_json = input()
            no_sched_json = input()
            sched_json = input()
        except EOFError:
            break

        cache_key = (prog_json, no_sched_json)
        cached = representation_cache.get(cache_key)
        if cached is None:
            program_json = json.loads(prog_json)
            no_sched_json_parsed = json.loads(no_sched_json)
            cached = (
                program_json,
                get_representation_template(program_json, no_sched_json_parsed),
            )
            if cache_limit:
                representation_cache[cache_key] = cached
                representation_cache.move_to_end(cache_key)
                if len(representation_cache) > cache_limit:
                    representation_cache.popitem(last=False)
        else:
            representation_cache.move_to_end(cache_key)

        program_json, (
            prog_tree,
            comps_repr_templates_list,
            loops_repr_templates_list,
            comps_placeholders_indices_dict,
            loops_placeholders_indices_dict,
        ) = cached

        schedule_json = json.loads(sched_json)
        comps_tensor, loops_tensor, comps_expr_repr = get_schedule_representation(
            program_json,
            schedule_json,
            comps_repr_templates_list,
            loops_repr_templates_list,
            comps_placeholders_indices_dict,
            loops_placeholders_indices_dict,
        )

        batch_size, num_comps, _ = comps_tensor.shape
        flattened = comps_tensor.view(batch_size * num_comps, -1)
        first_part, vectors, third_part = seperate_vector(
            flattened, num_transformations=4, pad=False
        )
        first_part = first_part.view(batch_size, num_comps, -1)
        third_part = third_part.view(batch_size, num_comps, -1)
        tree_tensors = (
            prog_tree, first_part, vectors, third_part, loops_tensor, comps_expr_repr
        )
        speedup = model(tree_tensors)
        print(float(speedup.item()), flush=True)
