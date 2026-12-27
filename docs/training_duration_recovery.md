# Training-duration recovery protocol

## Why the original run was incomplete

Run [52015137615](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52015137615) reached the configured 300-minute GitHub Actions job timeout. The single job trained the Ordered Transformer, evaluated its held-out test set, then began the Recursive LSTM; the LSTM was interrupted in epoch 16 and the Orderless Transformer never started. This was a workflow orchestration/runtime failure, not a model exception.

The partial artifact (ID `17950658034`, SHA-256
`835a37e23bbc319463075ca3cbf9932a07543475fbd3ad7d9f0b47362691e71b`)
contains the complete common datasets, split metadata, Ordered Transformer 20-epoch
history/checkpoint, and LSTM training log. It does **not** contain a resumable LSTM
checkpoint or any Orderless Transformer training output. Therefore the staged LSTM
workflow intentionally restarts only LSTM at epoch 1; Ordered Transformer is not rerun.

## Immutable protocol

- Dataset revision: `d97fc54`.
- Candidate training programs: 5,000.
- Validation candidates: 1,000, deterministically split into 500 tuning and 500 held-out test programs using split seed 314159.
- Model/sampling seed: 42.
- Budget: 20 epochs per architecture.
- Device: CPU.
- Common schedule-filtered datasets from artifact 17950658034 are reused verbatim.
- Every architecture selects its checkpoint using tuning data only.

The staged LSTM and Orderless workflows download the original artifact by run ID and
verify metadata, gzip readability, exact JSONL program identities, split sizes, and
program-name disjointness before training. Each stage has its own hosted CPU job and
retained artifact. Neither stage evaluates held-out test data.

## Completed 20-epoch tuning evidence

All values below are program-weighted tuning MAPE (%); lower is better.

| Epoch | Ordered Transformer | Recursive LSTM | Orderless Transformer |
|---:|---:|---:|---:|
| 5 | 50.4986 | 88.2050 | 50.4481 |
| 10 | 47.1305 | 76.1732 | 47.8913 |
| 15 | 45.8129 | 72.9676 | 46.1371 |
| 20 | 44.7347 | 70.1718 | 45.9832 |
| Best epoch | 20 | 18 | 20 |
| Best tuning MAPE | 44.7347 | 68.6972 | 45.9832 |

The LSTM's best tuning MAPE was 68.6972% at epoch 18; epoch 20 ended at 70.1718%.
The Orderless Transformer reached 45.983205% at epoch 20. The Ordered Transformer
reached 44.7347% at epoch 20. These are tuning results, not held-out test metrics.

The evidence shows that five epochs is too early to assume sufficient training. Ten
epochs is also not a demonstrated plateau: all three models improved after epoch 10.
Twenty epochs is the best observed fixed diagnostic budget, but it is not proven
converged for Ordered or Orderless (both improved through epoch 20), nor does one
seed establish a generally optimal budget. Do not claim a universal epoch optimum.

## Artifact integrity

The staged artifacts are:

- LSTM run 52052971903, artifact 17959454596, 8,670,901 bytes,
  archive SHA-256 `dffe2f844d85dd33337e8dcf3d9605c03d642d8e4b5e1f60da868041d8bebb14`.
- Orderless run 52052974942, artifact 17957186814, 1,724,673 bytes,
  archive SHA-256 `5b6e9071bc822915ed190e5b02440a6e201b2cf7a0e287ff0184bb6487a4b708`.

Both ZIP archives pass integrity checks. All five non-manifest LSTM file hashes and
all four non-manifest Orderless file hashes independently match their embedded
SHA256SUMS entries. Both embedded manifests contain a self-entry equal to
SHA256(empty), not the hash of the completed manifest. This is a known artifact
generation defect: these artifacts were produced by workflow revisions before the
self-exclusion fix. The independently regenerated file-level manifest in
`reports/duration_stage_artifact_integrity_2026-12-27.json` records archive digests
and independently verified content hashes. The workflow source now excludes
SHA256SUMS from its own digest list for future artifacts.

## Held-out test caveat

The original workflow evaluated the Ordered Transformer on the held-out test set before
the other models finished and before the duration policy was fixed. This is a protocol
sequencing deviation. Do not use that test output for epoch selection or claims of an
unbiased final comparison. The staged training jobs do not touch held-out test data.
A final report must disclose prior exposure; use a fresh program-disjoint test set only
if a separate, pre-specified confirmatory evaluation is judged necessary.

## Completion criteria

1. Original artifact digest and file inventory verified.
2. Both staged workflows complete 20 tuning epochs with best checkpoints and histories.
3. Exact source datasets, split IDs, seed, epoch count, and CPU device are recorded.
4. Archive and content integrity independently verified; the embedded-manifest self-entry
   defect is explicitly disclosed and covered by the independent manifest.
5. Tests and documentation validation pass on the final PR head.
6. Any final held-out evaluation occurs only after the epoch/checkpoint policy is frozen,
   with prior Ordered test exposure explicitly disclosed.
7. No more than 10,000 training programs; no university GPU; no changes to main by this PR.
