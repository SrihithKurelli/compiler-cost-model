# Matched 5,000-program duration study — progress and artifact audit

Last audited: 2026-12-27 UTC. This is an evidence log, not a final results report.

## Immutable data source

- GitHub Actions source run: `52015137615`
- Source artifact: `17950658034`
- Downloaded ZIP SHA-256: `835a37e23bbc319463075ca3cbf9932a07543475fbd3ad7d9f0b47362691e71b` (matches GitHub artifact digest)
- Dataset: LOOPerSet v2.1, revision `d97fc54`
- Dataset sampling seed: `42`
- Validation split seed: `314159`
- Execution device: CPU
- Program identities: 5,000 train / 500 tune / 500 held-out test
- Common schedules: 629,951 train / 60,367 tune / 57,750 test
- Independent archive inspection found unique program names, zero cross-split overlap, zero duplicate schedule keys, and exactly one identity schedule per program.

The source artifact is immutable. All new staged training artifacts contain a source-integrity manifest whose six recorded source-file hashes match the original source artifact. Their `source_integrity.json` field `seed=42` is the **dataset sampling seed**, not the model seed.

## Missing seed/architecture replications

All five completed artifacts below were downloaded. For each:
1. The ZIP SHA-256 matched GitHub's artifact digest.
2. Every non-manifest entry in `SHA256SUMS` matched the extracted file bytes.
3. The source-integrity manifest hashes matched the immutable source artifact.
4. The history contained exactly epochs 1 through 20.
5. The selected epoch is the minimum `valid_program_mape` in the tuning history.

| Architecture | Model seed | Actions run | Artifact | Best epoch | Best tuning program MAPE |
|---|---:|---:|---:|---:|---:|
| Recursive LSTM | 2026 | `52095786506` | `17981892948` | 20 | 67.2830% |
| Ordered Transformer | 15 | `52095786336` | `17981834897` | 19 | 45.1702% |
| Ordered Transformer | 2026 | `52095786325` | `17981860001` | 16 | 45.3688% |
| Orderless Transformer | 15 | `52095786314` | `17981347911` | 18 | 45.7461% |
| Orderless Transformer | 2026 | `52095786316` | `17980059397` | 19 | 46.1623% |
| Recursive LSTM | 15 | `52095786361` | pending | pending | pending |

GitHub artifact ZIP digests:

- LSTM seed 2026: `c50d11ef00be34df9ca4503a7f1252779f09615b4dbd6026eeb4a5090887380b`
- Ordered seed 15: `10b8e570742f7eb13154274706e5271af0676414c448e3a94ea339d747a1ae2b`
- Ordered seed 2026: `995c9a395972d03ef7ce1f4f5e6172ecd1e4e9a1230531374c053ea35ee916b2`
- Orderless seed 15: `064a8f5666ca78021e0bb0056fc362ba44f20befce198e80b86d842bf72d3b2e`
- Orderless seed 2026: `fc247e77281ebf5d36d7d4284db34df272a28f47b43df6360853e55634cb620f`

### LSTM seed 15 infrastructure retry

Original attempt `52095786361` was terminated with exit code 143 while preparing validation data. The accepted failed-job retry is job `161189188389` in run `52095786361`. At the last check, source download and split verification had succeeded and the LSTM training step was still in progress. The job log endpoint returned `BlobNotFound`; no completion is claimed.

## Preserved seed-42 duration results

- Ordered Transformer: source artifact `17950658034`, 20 epochs, best tuning program MAPE 44.7347% at epoch 20.
- Recursive LSTM: run `52052971903`, artifact `17959454596`, 20 epochs, best tuning program MAPE 68.6972% at epoch 18.
- Orderless Transformer: run `52052974942`, artifact `17957186814`, 20 epochs, best tuning program MAPE 45.9832% at epoch 20.

The Ordered Transformer seed-42 held-out test was previously exposed. Do not describe that result as an untouched test. The seed-42 result remains preserved for historical comparison with this limitation stated.

The two dedicated seed-42 artifacts have a historical checksum-manifest defect: their `SHA256SUMS` files contain an entry for `SHA256SUMS` itself with the SHA-256 of an empty file. All other listed file checksums verified. The original archives were not altered; the outer GitHub artifact digests and source provenance remain preserved.

## Interpretation boundary

All percentages in the tables above are **tuning program-weighted MAPE used for checkpoint selection**. They are not held-out test metrics and are not a basis for final architecture ranking. Held-out evaluation, paired program-level analyses, and uncertainty intervals remain outstanding.

## Current pull request

PR #15 remains draft and unmerged: https://github.com/SrihithKurelli/compiler-cost-model/pull/15

The five training runs were launched from head `e8c288d0f89a1eb9e7700ccef46cfa69cf1ec36b`. Subsequent branch changes only correct Ordered Transformer job labels and remove PR-synchronization triggers that could cause duplicate expensive runs; the training commands, seeds, data, and model code were not changed. The current head must still pass CI and final workflow/config review.
