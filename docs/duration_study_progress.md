# Matched 5,000-program duration study — progress and artifact audit

Last audited: 2026-12-28 UTC. This is an evidence log, not a final results report.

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

## Later duplicate attempts (not the primary artifacts)

These five artifacts were created by PR-synchronization-triggered reruns. They are preserved and audited, but the earliest successful complete attempts in the duplicate-attempt table below are the primary artifacts. All five completed artifacts below were downloaded. For each:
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

Run `52095786361` is on attempt 4 after three failed attempts. Attempt 1 job `161088558927` and attempt 2 job `161165713760` failed; their log blobs were not retrievable for a conclusive root-cause diagnosis. Attempt 3 job `161189188389` completed the source download and split verification, then the runner received a shutdown signal (exit code 143) during tuning-data preparation; no model epoch had started. A fourth failed-job retry was accepted at 2026-12-27 15:30 UTC and was pending at the last check. The run is not complete and no LSTM seed-15 artifact exists yet.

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


## Duplicate successful attempts and primary-artifact rule

The repository artifact listing revealed earlier successful attempts for five of the same missing combinations. They were produced before the final PR-trigger cleanup. The workflows had both push-marker and pull-request path triggers, so opening/synchronizing the PR could enqueue another run. Per-workflow concurrency groups were configured with `cancel-in-progress: false`; the runs were queued rather than intentionally launched as parallel replicates. All artifacts are retained and must not be deleted.

To avoid selecting a result based on which tuning score looks best, the primary artifact for each duplicated combination is the **earliest successful complete run**. Later successful runs are retained as rerun/sensitivity evidence and are not counted as extra model seeds.

| Architecture | Seed | Primary run / artifact | Primary best epoch / tuning MAPE | Later duplicate run / artifact | Later best epoch / tuning MAPE |
|---|---:|---|---:|---|---:|
| Recursive LSTM | 2026 | `52095535380` / `17975895339` | 20 / 66.0087% | `52095786506` / `17981892948` | 20 / 67.2830% |
| Ordered Transformer | 15 | `52095779155` / `17975619797` | 20 / 45.0647% | `52095786336` / `17981834897` | 19 / 45.1702% |
| Ordered Transformer | 2026 | `52095770206` / `17976403961` | 16 / 45.3317% | `52095786325` / `17981860001` | 16 / 45.3688% |
| Orderless Transformer | 15 | `52095549930` / `17974708112` | 20 / 45.8891% | `52095786314` / `17981347911` | 18 / 45.7461% |
| Orderless Transformer | 2026 | `52095539748` / `17974867319` | 19 / 46.1623% | `52095786316` / `17980059397` | 19 / 46.1623% |

All ten artifacts were downloaded and their external ZIP digests matched GitHub. For each, source-data hashes match the immutable source artifact. For the older five, all non-self entries in `SHA256SUMS` verify; for the newer five, all entries verify. Transformer checkpoint-embedded epochs/MAPEs match their own histories and the positional-encoding flag matches the architecture. The earlier LSTM seed-2026 artifact has a state-dict-only checkpoint; its 20-epoch history and final training-log best MAPE agree (66.0087%), but the checkpoint itself does not embed its selected epoch.

The duplicate scores differ for some same-seed runs even though the training code and data hashes match. The staged workflows install `torch` without an exact version pin and do not record the resolved training-environment versions in each artifact. Therefore exact rerun determinism is not established. This is a reproducibility limitation; do not average duplicate attempts as if they were independent seeds. The primary-artifact rule above is fixed by run chronology, not by metric value.

The duplicate-trigger cause has been corrected: all six duration workflows are now push-marker-only (no `pull_request` trigger), and the Ordered Transformer jobs are named `train-ordered`. This prevents future PR synchronization from queuing another full training attempt. The active LSTM seed-15 retry is unaffected because it was already running from its original workflow revision.


## Expanded held-out test exposure audit

A wider artifact-library audit found that the historical 5-epoch pilot already evaluated **all three architectures** (Recursive LSTM, Ordered Transformer, Orderless Transformer) for each model seed (42, 2026, 15) on the same 500-program held-out identity set. The evidence is in:

| Historical pilot | Actions run | Artifact | Model seed | Epochs |
|---|---:|---:|---:|---:|
| 5-epoch matched pilot | `51912510052` | `17902625581` | 42 | 5 |
| 5-epoch matched pilot | `51930887261` | `17916050060` | 2026 | 5 |
| 5-epoch matched pilot | `51969564854` | `17927242190` | 15 | 5 |

Each artifact contains per-program test predictions and metrics for LSTM, Ordered Transformer, and Orderless Transformer (500 rows per model). All three pilot artifacts have dataset sampling seed 42 and use the same test program-name digest:

`df05a27a83e5a9bbe6682175caac022616fcc40ad412ab1098d8d2aacc176426`

I independently compared the test schedules in the seed-42 pilot artifact (`17902625581`) with the immutable source artifact (`17950658034`). The 500 program identities and all 57,750 schedule identities match exactly; the per-program schedule-identity digest is:

`c00d5f7f7f6ee2402759d28b0f00c1478aa793d7af5a56f8c6050c71b2e7f237`

The source artifact from run `52015137615` additionally contains 20-epoch Ordered Transformer seed-42 test predictions and metrics (MAPE 46.8870%, Spearman 0.5798, nDCG 0.9081, nDCG@5 0.7377, nDCG@1 0.6837, top-1 optimal 9.6%, mean regret 98.4386%, median regret 37.3842%, P90 regret 233.5223%).

**Corrected methodological disclosure:** the fixed 500-program / 57,750-schedule held-out set is not an untouched test for any of the three architectures or any of the three model seeds. It was evaluated in the historical 5-epoch pilot for all nine seed/architecture combinations, and the Ordered Transformer seed-42 evaluation was also performed in the 20-epoch source run. The 20-epoch checkpoints are still selected using tuning data only, and the held-out set is not fed into training or early stopping; however, prior test metrics were generated and exposed. The final 20-epoch results must therefore be described as evaluation on a **previously exposed benchmark holdout**, not as fresh unbiased generalization estimates. Preserve the requested fixed identities for comparability, and recommend a new independent test set before making external generalization claims.


### Trigger-filter follow-up

A later metadata-only workflow edit exposed one remaining trigger-filter issue: the two Ordered Transformer workflows also listed their own workflow YAML files in `push.paths`. Updating those files queued two more runs, `52131365660` (Ordered seed 15) and `52131368918` (Ordered seed 2026). Both were pending with no job record at the last check. The workflows have now been corrected so **only their explicit marker files** trigger training; workflow-file edits no longer start model runs. These two queued attempts, if they start, are noncanonical duplicates and will be preserved/audited, not counted as primary results. The existing per-workflow concurrency groups remain in place.


## Recovery follow-up — 2026-12-28 10:13 JST

The original LSTM seed-15 retry (run `52133677901`, attempt 4, job `161330223866`) failed with runner exit 143 during validation feature extraction. The derived-cache recovery fix was committed on this branch:
- `06f515717e75df1f7114e7d8dc1ca80a93b7943e`: per-worker completion markers, 100-program flush cadence, incomplete-worker-only rebuild, worker exit-code checks.
- `ce39cb47a2a6b230785f0846cf9f058d925db37a`: regression tests for interrupted-worker recovery and zero workers.
- `810edf4d0346943afdc66abfc8a9c087526fd20e`: retry marker update.

The recovery test workflow `52186859875`, job `161377149350`, completed successfully. GitHub job steps show unit tests, the original LSTM baseline smoke test, and Python module compilation all passed.

The corrected LSTM seed-15 run `52186854825`, job `161377132948`, completed successfully on 2026-12-28 at 01:34:38 UTC. All workflow steps passed: CPU dependency installation, immutable source download, split-invariant verification, 20-epoch training, checkpoint/history preservation, output verification, provenance recording, checksum generation, and artifact upload. GitHub artifact `18013715706` (`duration-lstm-seed15-5000-20epochs`) is present, unexpired, 8,561,526 bytes, with GitHub SHA-256 `54c2f94225842c4232d940e04cfa23c597ea83ee67fc33474bce728d5762512f`. Independent download reproduced that exact outer digest. All seven non-manifest internal checksums verify. Metadata records LSTM seed 15, CPU, 5,000/500/500 programs, 629,951/60,367/57,750 schedules, source run/artifact `52015137615`/`17950658034`, revision `d97fc54`, sampling seed 42, split seed 314159, Python 3.11.18, and PyTorch 2.16.0+cpu. The 20-epoch history selects epoch 18 by tuning program-weighted MAPE 68.8720%; the state-dict-only checkpoint has 46 finite tensors. As expected for this LSTM checkpoint format, the selected epoch is inferred from history and the training loop rather than embedded in the state dict. The full training log includes completion and checkpoint-path markers. The artifact is now counted as complete.

A frozen-evaluation workflow defect was found during review: its seed-15 LSTM download still referenced failed run `52095786361`. The workflow was corrected in commit `34ef7847a57567d2e584b85fabd7449e72725469` to download from run `52186854825`; the artifact name remains `duration-lstm-seed15-5000-20epochs`. The evaluation must not be triggered until this run has successfully uploaded a fully audited artifact.

The README's XGBoost section previously labelled the historical 1,000-training-program protocol as the matched evaluation protocol. Commit `1b272d8829ec1fffa632738ee925eec6850a8d9a` now explicitly separates that historical 1,000-program experiment from the cap-limited 1,000-round matched 5,000-program pilot (run `52129493072` / artifact `17983648654`) and the final matched 5,000-program 2,000-round run (run `52131160973` / artifact `17985047007`). Historical tables and commands are retained.

No evaluation run, merge, or main-branch write was initiated. Exact PR-head CI and full research acceptance remain outstanding.


## Follow-up verification — 2026-12-28 01:40 UTC

- Downloaded artifact `18013715706` from successful run `52186854825`; independently computed outer ZIP SHA-256 `54c2f94225842c4232d940e04cfa23c597ea83ee67fc33474bce728d5762512f`, matching GitHub's artifact digest.
- Independently verified all seven payload checksums listed in `SHA256SUMS`; verified 20 history rows for epochs 1–20 and selected epoch 18 at 68.8720% tuning program-weighted MAPE; verified the 46-tensor LSTM state dict is finite.
- Confirmed source provenance and split counts match the immutable common-data source manifest: revision `d97fc54`, sampling seed 42, split seed 314159, 5,000/500/500 programs and 629,951/60,367/57,750 schedules, CPU-only.
- PR #15 remains open/draft at head `a81d0bf7318d72ae2c6dff17d21c245950350998`; exact-head Python test run `52200684526` completed successfully (job `161421524177`; unit tests, original LSTM smoke test, and compileall all passed). The recovery test run `52186859875` also passed.
- PR #16 remains open/draft at head `cb25b080502ff4e2c3ea4c38b39bd78580a21432`; its exact-head Python test run `52133009822` remains successful. No reviews, inline comments, or conversation comments were returned for PR #15 in the latest API checks.
- The held-out evaluation workflow now points to the completed LSTM seed-15 run `52186854825`. It has not been triggered. Before triggering, complete a deeper audit of prediction-level schedule identity matching, XGBoost archive identity/checksum semantics, and evaluation/report aggregation. The fixed holdout remains previously exposed and must not be described as untouched.

No evaluation run, merge, main-branch write, artifact deletion, or GPU work was initiated in this update.

## Final matched evaluation — 2026-12-28

The nine primary neural checkpoints and the matched XGBoost artifact have now been evaluated on the fixed 500-program / 57,750-schedule benchmark. Frozen evaluation run `52237659416`, job `161539615324`, completed successfully and uploaded artifact `18026573899` (`duration-heldout-comparison-3-seeds-4-models`). The outer ZIP SHA-256 is `6a6d5b2ced37265389af742caa407049211af49cb3609b38934880b0a46dce72`.

The output contains 139 ZIP members: 138 payload files covered by `SHA256SUMS`, plus the checksum manifest. All 138 payload digests and ZIP CRCs were independently verified. All 12 prediction files contain the same exact 57,750 unique `(program_name, schedule_index)` identities. The 18 paired comparisons contain 500 matched programs each.

The final result tables, per-seed values, checkpoint selection, provenance, held-out exposure, statistical protocol, and interpretation of LSTM regret outliers are recorded in [duration_study_final_results.md](duration_study_final_results.md). In brief, Ordered Transformer has the lowest mean MAPE; XGBoost has the strongest mean ranking metrics and top-1 schedule selection; Recursive LSTM has substantially weaker ranking and highly skewed regret. The fixed held-out benchmark remains previously exposed and must not be described as a fresh untouched test.

The independent pinned-version result-audit workflow at `.github/workflows/duration-results-audit.yml` passed in [run 52247911319](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52247911319) using SciPy 1.17.1. It verified the immutable artifact digest, all 138 payload checksums, exact identities across all 12 prediction files, nine neural checkpoint audits, per-seed and across-seed summaries, all paired bootstrap intervals, 126 Wilcoxon tests, and all 21 Holm correction families. The machine-readable report is preserved as artifact `18030718312`. Exact-head Python CI passed for PR #15 in run `52248087273` on `c0daf5a572c420714a2f230e7f7113f02b841602` and for PR #16 in run `52248147208` on `162f496ccff1a938464a4d04396da1f3207f7480`. Both PRs have now been merged normally. PR #16 merged at `78cb7ffebbd9eda8cfffc85d514cf5875e520195`; PR #15 merged at `9b1e7aea431d245dd7b2b80504b7d112d5ed1714`. The integrated PR #15 CI passed in run `52248706156`; post-merge main CI passed after PR #16 in run `52248616062` and after PR #15 in run `52248861168`. The independent pinned result audit passed in run `52247911319` and its report is artifact `18030718312`.

A 10,000-program extension is deferred for this submission. The 5,000-program three-seed/four-model matrix is complete; doubling the training population would materially expand CPU time without being required to close the current comparison. This is a scope decision, not a claim of technical impossibility. No 10,000-program run was performed.
