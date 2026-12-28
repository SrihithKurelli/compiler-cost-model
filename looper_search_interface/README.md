# Model–search interface

This is the inference bridge between LOOPer's C++ polyhedral search and the Python cost
model. The search process launches `main.py` as a long-lived subprocess and, for every
candidate schedule it wants scored, writes three JSON lines to the process's stdin and
reads one predicted speedup back from stdout.

It is **self-contained**: it does not import the training repository. The only third-party
dependencies are `torch`, `numpy`, and `sympy`.

**Supported model scope:** this interface currently loads and serves the Recursive-LSTM
`LOOPerCostModel` checkpoint format only. It is not a generic loader for the
transformation-sequence Transformer or the XGBoost baseline. Those two models are
included in the matched offline training/evaluation study; their checkpoints must not
be passed to this entry point. Supporting them in the live C++ search protocol would
require separate architecture-specific inference adapters and feature pipelines.

The frozen duration-evaluation workflow smoke-tested this three-line search protocol
with a real trained LSTM checkpoint. This verifies the LSTM bridge, not deployment of
the Transformer or XGBoost models.

## Files

| File | Role |
| --- | --- |
| `main.py` | Entry point: loads the model, then loops reading schedules from stdin and printing predicted speedups. |
| `json_to_tensor.py` | Turns the search module's program/schedule JSON into the model's fixed-size input tensors. |
| `model.py` | The cost-model network (`LOOPerCostModel`, a recursive-LSTM regressor). |

## Protocol

Per candidate, the search writes three single-line JSON documents to stdin:

1. `program_json` — the program annotation (`memory_size`, `iterators`, `computations`).
2. `no_sched_json` — the unscheduled program (used to build the base loop-nest tree); must
   carry `tree_structure` and no fusions.
3. `sched_json` — the candidate schedule: per-computation `tiling`, `unrolling_factor`,
   `parallelized_dim`, `shiftings`, and a `transformations_list` of 16-element affine tags
   (interchange / reversal / skewing), plus program-level `fusions` and `tree_structure`.

`main.py` prints one line per candidate: the predicted speedup as a float.

## Configuration

Set via environment variables:

- `MODEL_WEIGHTS_PATH` — path to the trained checkpoint. Use the weights produced by
  training the cost model (e.g. `best_model_looperset_pact25_compact.pt`). If the path
  ends in `part0.pt` / `part_0.pt` an untrained model is used (search bootstrapping).
- `TIRAMISU_ROOT` — Tiramisu installation root (required by the search integration).
- `layers` / `dropouts` — optional space-separated architecture overrides. They are
  honored by the entry point and must match the checkpoint exactly.
- `LOOPER_TORCH_THREADS` — CPU intra-op thread count (default `1`).
- `LOOPER_REPRESENTATION_CACHE_SIZE` — LRU cache size for program representations
  (default `128`; set `0` to disable). This bounds memory during long searches.

The network hyperparameters are fixed to match the trained model: `input_size=846`,
computation-embedding layers `600 350 200 180`, dropout `0.05`. They can be overridden
with the `layers` / `dropouts` environment variables but must match the checkpoint.

## Example

```bash
export MODEL_WEIGHTS_PATH=/path/to/best_model_looperset_pact25_compact.pt
export TIRAMISU_ROOT=/path/to/tiramisu
printf '%s\n%s\n%s\n' "$PROGRAM_JSON" "$NO_SCHED_JSON" "$SCHED_JSON" | python main.py
```

The interface uses the same recursive model state-dict layout and feature construction as training. A deterministic smoke fixture exercises the three-line protocol; the duration-evaluation workflow also loads a real staged checkpoint through this entry point. Standard output is reserved for one numeric prediction per candidate; diagnostics/errors go to standard error.
