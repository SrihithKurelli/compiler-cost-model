# LOOPerCostModel

[![Python CI](https://github.com/SrihithKurelli/compiler-cost-model/actions/workflows/python-ci.yml/badge.svg?branch=main)](https://github.com/SrihithKurelli/compiler-cost-model/actions/workflows/python-ci.yml)

A learned cost-model research project for the [LOOPer](https://ieeexplore.ieee.org/document/11282943)
polyhedral autoscheduler. This repository contains the original Recursive-LSTM model,
a transformation-sequence Transformer (ordered and orderless variants), and an
order-agnostic XGBoost baseline.

> **Research status:** The matched 5,000-training / 500-tuning / 500-held-out-program,
> three-seed, 20-epoch CPU comparison is complete. The final frozen evaluation and
> independent artifact audit passed. The final benchmark holdout was exposed in earlier
> pilot evaluations, so results are comparative benchmark results—not fresh,
> untouched-test generalization estimates.

## Start here

| If you want to… | Read |
| --- | --- |
| Understand the final study and its findings | [Final results](docs/duration_study_final_results.md) |
| Find the documentation map and submission caveats | [Documentation index](docs/README.md) |
| Reproduce the matched XGBoost experiment | [XGBoost experiment record](docs/xgboost_matched_5000_progress.md) |
| Review the complete experiment chronology and recovery history | [Duration-study progress log](docs/duration_study_progress.md) |
| Use the live C++ search interface | [Search-interface guide](looper_search_interface/README.md) |

## Final matched-study snapshot

All values are mean ± sample standard deviation across model seeds 42, 2026, and 15.
Lower MAPE/regret is better; higher ranking and top-1 values are better.

| Model | MAPE (%) ↓ | Spearman ↑ | nDCG ↑ | Top-1 optimal (%) ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ordered Transformer | **46.8658 ± 0.1185** | 0.5765 ± 0.0031 | 0.9083 ± 0.0009 | 9.93 ± 0.42 |
| Orderless Transformer | 48.5115 ± 0.5768 | 0.5690 ± 0.0034 | 0.9066 ± 0.0003 | 8.93 ± 0.42 |
| Recursive LSTM | 67.1056 ± 0.9515 | 0.2736 ± 0.0315 | 0.8304 ± 0.0062 | 4.40 ± 1.00 |
| XGBoost | 75.8724 ± 0.2208 | **0.6384 ± 0.0034** | **0.9235 ± 0.0010** | **14.00 ± 1.11** |

**Interpretation:** Ordered Transformer has the lowest mean MAPE. XGBoost has the strongest
ranking metrics and top-1 schedule selection. There is no universal winner across
objectives. The Recursive LSTM has substantially weaker ranking and highly skewed
schedule-selection regret. The full metric tables, per-seed evidence, statistical
protocol, and limitations are in the [final results record](docs/duration_study_final_results.md).

**Evaluation caveat:** The 500-program / 57,750-schedule holdout was evaluated in
historical five-epoch pilots for all architectures and seeds; Ordered Transformer seed 42
was also evaluated in the earlier 20-epoch source run. Checkpoint selection in the final
study used tuning data only, but the holdout is previously exposed. See the final results
record for the full disclosure and recommended next step.

## Project overview


LOOPerCostModel is the learned cost model of the [LOOPer](https://ieeexplore.ieee.org/document/11282943)
polyhedral autoscheduler. Given a program and a candidate sequence of loop
transformations (a *schedule*), it predicts the **speedup** that schedule would achieve,
allowing the autoscheduler's search to rank transformations without compiling and running
each candidate.

The model is a tree-structured neural network that mirrors a program's loop nest. It reads
two kinds of features:

- **Program features** — the untransformed program's structure: the loop-nest tree, each
  computation's iteration domain (as an affine-constraint matrix), its memory-access
  matrices, and its arithmetic expression tree.
- **Schedule features** — the applied transformations: interchange, reversal, skewing,
  tiling, unrolling, parallelization, shifting, and fusion.

These are embedded bottom-up — sequences of affine transformations and expression
operations by LSTMs, then computations and loops by a recursive network that follows
the loop-nest hierarchy — and regressed to a single predicted speedup. The model is trained to
minimize mean absolute percentage error (MAPE) against measured speedups, defined as
`initial_execution_time / min(execution_times)`.

It trains directly on the [LOOPerSet](https://huggingface.co/datasets/Mascinissa/LOOPerSet)
dataset with no manual preprocessing.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # or: pip install -e .
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0. A GPU is optional — the code runs unchanged on
CPU or GPU (see [Configuration](#configuration)).

## Data

LOOPerCostModel reads LOOPerSet's gzipped JSON-Lines splits directly. Download the
`pact25` compact split (the one used to train the published model) from the
[dataset card](https://huggingface.co/datasets/Mascinissa/LOOPerSet):

```python
from huggingface_hub import hf_hub_download
for name in ["looperset_v2_pact_train_compact.jsonl.gz",
             "looperset_v2_pact_validation_compact.jsonl.gz"]:
    hf_hub_download(repo_id="Mascinissa/LOOPerSet", repo_type="dataset",
                    filename=f"data/pact25/{name}", revision="v2.1",
                    local_dir="LOOPerSet")
```

Point `data.train_file` / `data.valid_file` at any LOOPerSet split (e.g. the larger `full`
split, or the standard variants that retain raw source and IR).

## Usage

Every command reads `configs/default.yaml` and accepts `key=value` overrides on the command
line. All artifacts — the feature cache, batched tensors, checkpoints, and logs — are
written under `experiment.base_path`.

Prepare the batched dataset (feature extraction + batching; run once per split):

```bash
python -m looper_cost_model.prepare_data --config configs/default.yaml
```

Train (any split not yet prepared is prepared automatically):

```bash
python -m looper_cost_model.train --config configs/default.yaml training.device=cuda:0
```

Evaluate a checkpoint on the validation split:

```bash
python -m looper_cost_model.evaluate --config configs/default.yaml \
    eval.weights_path runs/pact25/weights/best_model_looperset_pact25_compact.pt
```

Predict schedule speedups for the programs in a LOOPerSet file:

```bash
python -m looper_cost_model.predict --config configs/default.yaml \
    eval.weights_path <checkpoint.pt> data.valid_file <programs.jsonl.gz>
```

### A quick run on CPU

A 60-program slice is bundled under `.testdata/` for a fast local check:

```bash
python -m looper_cost_model.train \
    experiment.base_path=./runs/mini \
    data.train_file=.testdata/mini.jsonl.gz \
    data.valid_file=.testdata/mini.jsonl.gz \
    data.batch_size=256 data.min_functions_per_footprint=0 \
    training.device=cpu training.max_epochs=5
```

## Configuration

Configuration is a set of typed dataclasses (see `looper_cost_model/config.py`) with
defaults in `configs/default.yaml`, layered as *defaults → `--config` file → CLI
overrides*. The most useful options:

| Key | Description |
| --- | --- |
| `experiment.base_path` | Output root for cache, batches, checkpoints, and logs |
| `data.train_file`, `data.valid_file` | LOOPerSet `*.jsonl.gz` splits |
| `data.batch_size` | Datapoints per batch |
| `data.nb_workers` | Parallel feature-extraction workers |
| `data.min_functions_per_footprint` | Drop rare loop-nest shapes with too few programs (`0` keeps all) |
| `training.device` | `cpu` or `cuda:N` — the only device switch |
| `training.lr`, `training.max_epochs` | Constant learning rate and epoch count |

**Device handling.** `training.device` is the single switch; there is no separate GPU code
path. Cached tensors are stored on CPU and, at load time, as many batches as fit within a
GPU-memory budget are placed on the device while the rest stream from host memory. Moving a
workflow from CPU to GPU requires no code change.

## Project layout

```
looper_cost_model/
  constants.py        Fixed input dimensions and drop-condition exceptions
  config.py           Typed configuration (YAML + CLI overrides)
  data/
    looperset.py      LOOPerSet schema adapter: streaming, tree building, schedule normalization
    features.py       Program + schedule -> fixed-size input tensors
    dataset.py        Parallel feature extraction, caching, and batching
  model.py            The recursive-LSTM cost model
  train.py            Training loop (MAPE objective, constant LR, checkpointing)
  evaluate.py         Per-program metrics (MAPE, Spearman, nDCG)
  predict.py          Schedule-speedup inference
  prepare_data.py     Offline dataset preparation
configs/default.yaml  Default configuration
tests/test_smoke.py   End-to-end smoke test on the bundled slice
```

## Upstream paper reference (not this study's result)

These are the published reference figures for the original Recursive-LSTM model trained on the full `pact25` split (100 epochs on an A100 80 GB, approximately seven hours): **27.8% MAPE**, **0.77 Spearman rank correlation**, and **0.96 nDCG** on the paper's held-out validation programs. They are not results from the matched 5,000-program CPU study documented above.

## Transformation-sequence Transformer (research extension)

The repository also contains a separate Transformer cost model under
`looper_cost_model/transformer/`. It consumes the ordered
`transformations_list` sequence and program-level context, and predicts speedup
relative to the unoptimized program. The original recursive-LSTM implementation above
remains unchanged and is retained as the baseline.

The Transformer vocabulary covers all eight transformation types represented by the
LOOPerSet v2.1 schema: interchange, skewing, tiling, reversal, parallelization,
unrolling, fusion, and shifting. The target is
`max(initial_execution_time / execution_time, 0.01)`, matching the lower-bound
clipping convention used by the LSTM pipeline.

### Data expected by the Transformer

The Transformer loader expects the cleaned JSONL files produced by
`scripts/clean_looperset.py`: each schedule must have exactly one pooled
`execution_times` value, and each program must have a valid positive
`initial_execution_time`. Use the pinned LOOPerSet v2.1 PACT compact source
revision rather than the moving dataset `main` branch:

- [LOOPerSet v2.1 PACT data at the pinned revision](https://huggingface.co/datasets/Mascinissa/LOOPerSet/tree/d97fc54/data/pact25)
- Dataset license: CC-BY-4.0.

The Transformer training implementation currently materializes the cleaned split and
its schedule samples in memory. Start with the 100/1,000/5,000-program pilot subsets;
do not launch a full 73,000-program run until the memory-efficient data pipeline has
been completed and profiled.

### Train and evaluate the Transformer

Run these commands from the repository root. Adjust the data paths to wherever the
cleaned files are stored:

```bash
python -m looper_cost_model.transformer.train \
  --train ../data/processed/looperset_train_1000_cleaned.jsonl.gz \
  --valid ../data/processed/looperset_validation_300_cleaned.jsonl.gz \
  --output ./runs/transformer_pilot_1000 \
  --epochs 20 --batch-size 256 --seed 42 --device auto
```

Device selection supports `auto`, `cpu`, `mps`, `cuda`, and `cuda:N`.
`auto` prefers CUDA, then Apple MPS, then CPU. Explicitly requested but
unavailable accelerators raise an error instead of silently falling back.

Evaluate a checkpoint with:

```bash
python -m looper_cost_model.transformer.evaluate \
  --data ../data/processed/looperset_validation_300_cleaned.jsonl.gz \
  --checkpoint ./runs/transformer_pilot_1000/best_transformer.pt \
  --output ./runs/transformer_pilot_1000/analysis \
  --device auto
```

The evaluator reports schedule/program MAPE, Spearman correlation, nDCG,
nDCG@5, nDCG@1, top-1 optimal selection, and schedule-selection regret.

Train with `--no-positional-encoding` to run the order ablation:

```bash
python -m looper_cost_model.transformer.train \
  --train ../data/processed/looperset_train_common_seed42.jsonl.gz \
  --valid ../data/processed/looperset_validation_tune_common_seed42.jsonl.gz \
  --output ./runs/transformer_orderless \
  --epochs 10 --batch-size 256 --seed 42 --device cpu \
  --no-positional-encoding
```

Without positional encodings, the Transformer encoder is permutation-invariant over
transformation tokens: it retains the multiset of transformation types and their
numerical features, but cannot use their original sequence positions. Checkpoints store
this setting so the evaluator reconstructs the correct architecture automatically.

### Matched Transformer/LSTM research protocol

The GitHub Actions workflow
`.github/workflows/looperset-matched-comparison.yml` runs reproducible CPU comparisons
against the original recursive-LSTM baseline. It pins LOOPerSet v2.1 at revision
`d97fc54`, applies the same compatibility audit and common accepted schedules to both
models, and records the configuration and artifacts for each run.

The matched workflow uses three program-level partitions:

1. **Training programs** fit model parameters.
2. **Tuning programs** select the best checkpoint using program-weighted validation MAPE.
3. **Held-out test programs** are never used for checkpoint selection and are used only
   for final prediction, ranking, and schedule-selection metrics.

The candidate validation sample is split by program (not by schedule), so all schedules
belonging to one program stay in the same partition. The split is deterministic, and
training/validation candidate sampling uses a fixed sampling seed independently of the
model-training seed. Repeated training seeds therefore use the same sampled programs,
making seed-to-seed comparisons more interpretable.

Each matched run also trains an orderless Transformer on the same training and tuning
programs and evaluates it on the same held-out test programs. The paired analysis exports
per-program differences, 95% bootstrap confidence intervals, and Wilcoxon signed-rank
tests for prediction, ranking, and schedule-selection metrics. Interpret the pilot results
carefully: small candidate samples are feasibility evidence, not a substitute for a
larger held-out evaluation.

To trigger a run, push an `experiment-trigger.txt` file to a branch named
`experiment-runner/<name>` with exactly these four settings:

```text
TRAIN_PROGRAMS=1000
VALID_PROGRAMS=1000
EXPERIMENT_SEED=42
EXPERIMENT_EPOCHS=5
```

The validation count is the number of candidates before it is divided equally into tuning
and held-out test programs. Supported training/validation candidate counts and epoch
choices are defined in the workflow file. Each run uploads its metadata, audit reports,
checkpoints, predictions, paired statistics, and split manifest as a GitHub Actions
artifact.

### Historical five-epoch 5,000-program matched pilot (not the final result)

Three matched 5,000-program runs have completed successfully (model seeds 42, 2026, and 15). All use LOOPerSet revision `d97fc54`, dataset sampling seed 42, five epochs, and the same 5,000 training / 500 tuning / 500 held-out test programs. The three artifacts contain identical sets of 500 held-out test programs. Across the three seeds, the ordered Transformer outperformed the recursive LSTM on all reported mean metrics. The orderless Transformer showed similar MAPE and modestly stronger mean nDCG metrics, but not a uniform win across every ranking metric.

The seed-15 five-epoch pilot completed successfully on the pinned Ubuntu 24.04 runner; all model stages and artifact upload passed. Its audit found 5,000 valid training programs, 500 valid tuning programs, 500 valid test programs, and zero unexpected compatibility errors.

See the [historical five-epoch 5,000-program pilot report](docs/experiments/matched-5000-seed42.md) for three-seed mean ± sample SD, data audits, paired analyses, run provenance, limitations, and reproducibility information. The [seed-42 run](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51912510052), [seed-2026 run](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51930887261), and [seed-15 run](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51969564854) contain their respective checkpoints, predictions, split manifests, and audit outputs.

### Order-agnostic XGBoost feature baseline

The repository also includes an XGBoost regression baseline that predicts schedule
speedup from an order-agnostic, fixed-length feature representation. Unlike the
sequence-based Transformer, this baseline does not process the order of transformations.
Instead, it summarizes the program context and the transformations applied to each
schedule.

The feature vector contains **252 handcrafted features**, including:

- Program-level context and computation counts.
- Transformation-type counts and parameter statistics.
- Loop-level and transformation-parameter aggregates.
- Pairwise transformation-type co-occurrence features.
- Aggregate numerical statistics.

The model therefore retains information about which transformations and parameters
occur in a schedule, but discards their original sequence order. It does not use
execution time or target-derived values as input features.

The regression target is log speedup, where speedup is computed from the initial
execution time and the schedule execution time, with the lower bound clipped at
`0.01`. Schedule weights are adjusted so each program contributes an equal total
weight during training. Hyperparameters and early stopping are selected using the
program-level tuning partition.

#### Historical 1,000-program protocol

The following command and pilot table below document the **historical 1,000-training-program experiment** (1,000 train / 500 tune / 500 held-out programs). They are retained for reproducibility and must not be confused with the later matched 5,000-program experiments.

| Partition | Programs | Purpose |
| --- | ---: | --- |
| Training | 1,000 | Fit model parameters |
| Tuning | 500 | Select the number of boosting rounds |
| Held-out test | 500 | Previously exposed benchmark evaluation |

The comparison uses common accepted schedules so that the models are evaluated on
the same candidate schedules. The LOOPerSet source revision used by the experiment
workflow is pinned to `d97fc54`. Three model seeds (`42`, `15`, and `2026`) are
used with the same sampled programs and partitions.

Prepare the common accepted-schedule datasets using the repository's existing
cleaning, compatibility, and matched-split scripts before running the baseline.
Then run the model from the repository root:

```bash
python scripts/train_xgboost_baseline.py \
  --train data/processed/looperset_train_common_seed42.jsonl.gz \
  --tune data/processed/looperset_validation_tune_common_seed42.jsonl.gz \
  --test data/processed/looperset_validation_test_common_seed42.jsonl.gz \
  --output runs/xgboost_feature_baseline \
  --seeds 42 15 2026 --rounds 1000 --patience 50
```

The output directory contains per-seed model files, predictions, per-program
metrics, and summary files. `all_seed_summary.json` aggregates the results across
the three seeds.

The historical pilot results below belong only to that 1,000-training-program protocol.

#### Matched 5,000-program experiments (separate protocols)

Two later experiments use the immutable common source artifact (LOOPerSet revision `d97fc54`, sampling seed 42, split seed 314159; 5,000 train / 500 tune / 500 held-out programs; 629,951 / 60,367 / 57,750 schedules):

1. **1,000-round matched pilot:** run [#52129493072](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52129493072), artifact `17983648654`. This is a cap-limited pilot: seeds 42 and 2026 reached iterations 999 and 998. Do not treat it as the final tuned baseline.
2. **Final matched 2,000-round XGBoost:** run [#52131160973](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52131160973), artifact `17985047007`. The run used pinned dependencies, tuning-only early stopping with 100-round patience, saved tuning curves, and did not exhaust the 2,000-round cap. Its external ZIP SHA-256 is `9bbfa5cea30bf3109fdc59d491deb1ccbb11cd77fce5dfb0e6a61fbb7f5b1c1a`; the artifact's 19 internal file checksums were independently verified. The final metrics and identity manifest are preserved in the artifact; they must be used rather than the historical 1,000-program table above.

These 5,000-program runs use the same previously exposed fixed holdout described in the duration-study disclosure. Results are comparable on the requested identities but are not fresh unbiased generalization estimates.

#### Final 20-epoch, three-seed, four-model comparison

The completed CPU-only duration study compares Ordered Transformer, Orderless Transformer, Recursive LSTM, and the matched XGBoost baseline on the same 5,000/500/500 program split. Across three seeds, Ordered Transformer has the lowest mean MAPE (46.8658% ± 0.1185 sample SD); XGBoost has the strongest mean ranking metrics and top-1 optimal selection (14.00% ± 1.11%). The LSTM has substantially weaker ranking and very high, skewed schedule-selection regret. These are different objectives, so the result is not a universal win for one model.

The [final duration-study results and provenance record](docs/duration_study_final_results.md) contains the complete mean ± sample SD tables, per-seed checkpoint selection, artifact register, paired statistical protocol, LSTM regret analysis, reproducibility details, and the required previously-exposed-holdout disclosure.

#### Earlier pilot results (not the final four-model comparison)

The following table reports mean and sample standard deviation across the three
training seeds on the held-out test programs. The Transformer values are from the
matched ordered-Transformer experiment.

| Metric | Ordered Transformer | XGBoost feature baseline |
| --- | ---: | ---: |
| MAPE (%) ↓ | 56.641 ± 0.998 | 83.01 ± 0.31 |
| Spearman correlation ↑ | 0.3880 ± 0.0076 | 0.6000 ± 0.0019 |
| nDCG ↑ | 0.8411 ± 0.0046 | 0.9169 ± 0.0005 |
| nDCG@5 ↑ | 0.5778 ± 0.0139 | 0.7536 ± 0.0031 |
| nDCG@1 ↑ | 0.5303 ± 0.0046 | 0.7131 ± 0.0020 |
| Top-1 optimal selection (%) ↑ | 6.73 ± 0.76 | 14.47 ± 0.46 |
| Mean regret (%) ↓ | 700.66 ± 25.67 | 100.96 ± 1.92 |

Lower MAPE indicates more accurate numerical speedup predictions. Higher Spearman
correlation and nDCG indicate better ranking of candidate schedules. Top-1 optimal
selection measures how often the model's highest-ranked schedule is actually the
best candidate in the evaluated set. Lower mean regret indicates a smaller performance
loss from selecting the model's top-ranked schedule instead of the optimal candidate.

In this pilot, the ordered Transformer achieves lower MAPE, while XGBoost achieves
better ranking metrics and top-1 optimal selection on the sampled held-out programs.
This illustrates that numerical prediction accuracy and schedule-ranking quality are
different objectives: a model can be less accurate in its predicted speedup values
while still ranking candidate schedules more effectively.

These results should be interpreted as **pilot evidence**, not proof that either
approach is universally better. The evaluation uses 500 held-out programs and three
training seeds. Broader claims require larger and more diverse held-out evaluations,
and paired statistical analysis should be considered when comparing models.

### Tests

The isolated unit tests do not require a full LOOPerSet download:

```bash
python -m pytest -q
python -m compileall -q looper_cost_model scripts tests
```

The test suite includes tests for the original model, Transformer components,
and the XGBoost feature representation.

GitHub Actions runs the repository's configured checks on pushes to the development
branches and on pull requests to `main`.


### Training-duration study (20 epochs)

A staged 20-epoch duration study uses the immutable LOOPerSet revision `d97fc54`, dataset sampling seed `42`, validation split seed `314159`, and fixed 5,000 training / 500 tuning / 500 held-out program identities (629,951 / 60,367 / 57,750 common schedules). The model seeds are `42`, `2026`, and `15`; model seed is distinct from dataset sampling seed. Training is CPU-only, and checkpoint selection uses tuning program-weighted MAPE only.

Seed-42 results are preserved:

| Architecture | Best tuning epoch | Best tuning program MAPE |
| --- | ---: | ---: |
| Ordered Transformer | 20 | 44.7347% |
| Recursive LSTM | 18 | 68.6972% |
| Orderless Transformer | 20 | 45.9832% |

The missing architecture/seed combinations are being completed and audited; see [the live duration-study progress and artifact audit](docs/duration_study_progress.md). That log records exact run/artifact IDs, duplicate attempts, selected-checkpoint rules, checksums, and current blockers. Do not interpret tuning MAPE as held-out performance.

**Held-out exposure limitation:** the historical five-epoch pilot artifacts contain test predictions and per-program metrics for all three architectures and all three model seeds. Their 500 test program identities and 57,750 schedule identities match the fixed holdout used by this duration study. The Ordered Transformer seed-42 test was also evaluated in the original 20-epoch source run. Therefore this holdout is **previously exposed**, not untouched. The 20-epoch training and checkpoint selection remain tuning-only, but later test metrics must not be described as fresh unbiased generalization estimates. A new independent test set is required before making external generalization claims.

The original seed-42 archive has a historical self-checksum defect in two embedded manifests; all non-self payload checksums and external artifact digests were verified. See [the artifact-integrity report](reports/duration_stage_artifact_integrity_2026-12-27.json) and the progress log.

Artifacts: [immutable source run #52015137615](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52015137615), [seed-42 LSTM run #52052971903](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52052971903), and [seed-42 Orderless run #52052974942](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52052974942).

## Citation

If you use this cost model, please cite the LOOPer paper and the LOOPerSet dataset:

```bibtex
@INPROCEEDINGS{looper,
  author={Merouani, Massinissa and Boudaoud, Afif and Aouadj, Iheb Nassim and Tchoulak, Nassim and Bernou, Islem Kara and Benyamina, Hamza and Tayeb, Fatima Benbouzid-Si and Benatchba, Karima and Leather, Hugh and Baghdadi, Riyadh},
  booktitle={2025 34th International Conference on Parallel Architectures and Compilation Techniques (PACT)},
  title={LOOPer: A Learned Automatic Code Optimizer For Polyhedral Compilers},
  year={2025}, pages={201-215}, doi={10.1109/PACT65351.2025.00028}}

@misc{looperset,
  title={LOOPerSet: A Large-Scale Dataset for Data-Driven Polyhedral Compiler Optimization},
  author={Massinissa Merouani and Afif Boudaoud and Riyadh Baghdadi},
  year={2025}, eprint={2510.10209}, archivePrefix={arXiv}, primaryClass={cs.PL},
  url={https://arxiv.org/abs/2510.10209}}
```

## License

Released under the MIT License (see `LICENSE`). The LOOPerSet dataset is distributed under
CC-BY-4.0.
