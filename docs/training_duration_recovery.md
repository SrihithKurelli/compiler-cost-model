# Training-duration recovery protocol

## Why the original run was incomplete

Run [52015137615](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52015137615) reached the configured 300-minute GitHub Actions job timeout. The single job trained the Ordered Transformer, evaluated its held-out test set, then began the Recursive LSTM; the LSTM was interrupted in epoch 16 and the Orderless Transformer never started. This is a workflow orchestration/runtime failure, not a model exception.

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
verify the metadata, gzip readability, 500/500 split sizes, and program-name disjointness
before training. The verifier fully reads each gzip stream to EOF (checking CRC/truncation), records SHA-256 checksums, and confirms train/tuning/test program-name disjointness. Each stage has its own hosted CPU job and its own retained artifact.
Neither stage evaluates held-out test data.

## Existing Ordered Transformer evidence

The retained tuning program MAPE is:

| Epoch | Program MAPE (%) |
|---:|---:|
| 5 | 50.4986 |
| 10 | 47.1305 |
| 15 | 45.8129 |
| 20 | 44.7347 |

The validation metric improves through epoch 20; convergence is not established.
LSTM's retained log gives 86.4664% at epoch 4, 88.2099% at epoch 5, 73.9483% at
epoch 10, and 69.8532% at epoch 15. The LSTM epoch 16 was interrupted. No Orderless
curve exists yet. These results do not support selecting a universal 5-, 10-, or
20-epoch policy. Any policy must be determined from tuning curves only.

## Held-out test caveat

The original workflow evaluated the Ordered Transformer on the held-out test set before
the other models finished and before the duration policy was fixed. This is a protocol
sequencing deviation. Do not use that test output for epoch selection or claims of
unbiased final comparison. The staged training jobs do not touch the held-out test set.
A final report must disclose this prior exposure; use a fresh program-disjoint test set
only if a separate, pre-specified confirmatory evaluation is judged necessary.

## Completion criteria

1. Original artifact digest and file inventory verified.
2. Staged LSTM and Orderless jobs both finish, each with 20 tuning epochs, best checkpoint,
   explicit history, and checksum manifest.
3. Exact source datasets, split IDs, seed, epoch count, and CPU device are recorded.
4. Tests and documentation validation pass.
5. Final evaluation is performed only after the epoch/checkpoint policy is frozen, with
   the prior Ordered test exposure explicitly disclosed.
6. No more than 10,000 training programs; no university GPU; no changes to main by this PR.
