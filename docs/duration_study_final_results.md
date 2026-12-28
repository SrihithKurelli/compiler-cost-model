# Matched 5,000-program duration study — final results and acceptance record

Last updated: 2026-12-28 UTC.

This document records the completed 20-epoch comparison of Ordered Transformer, Orderless Transformer, Recursive LSTM, and XGBoost on the same fixed program/schedule identities. It is an evidence record for the repository, not the course submission report; the latter will be written against the instructor's template.

## Executive result

All nine neural checkpoints (three architectures × three model seeds) completed 20 CPU training epochs. The matched XGBoost baseline completed its 2,000-round tuning protocol on the same immutable data. The frozen evaluation workflow completed successfully and evaluated all 12 model/seed combinations (including XGBoost) on exactly 500 programs and 57,750 schedule identities per combination.

Across the three model seeds:

- **Ordered Transformer** achieved the lowest mean MAPE (46.8658% ± 0.1185 sample SD).
- **XGBoost** achieved the strongest mean Spearman (0.6384 ± 0.0034), nDCG (0.9235 ± 0.0010), nDCG@5 (0.7716 ± 0.0026), nDCG@1 (0.7298 ± 0.0048), and top-1 optimal selection (14.00% ± 1.11%).
- **Orderless Transformer** was close to Ordered Transformer but did not surpass it on mean MAPE or the reported ranking metrics.
- **Recursive LSTM** was weaker on ranking and schedule selection in this matched experiment. Its mean regret has very large outliers and should be interpreted with its median and P90, not mean alone.

There is no single model that wins every objective. The Transformer has the strongest cost-prediction MAPE, while XGBoost is strongest on ranking and top-1 schedule selection in this benchmark.

## Experimental protocol

| Item | Setting |
| --- | --- |
| Dataset | LOOPerSet v2.1, revision `d97fc54` |
| Dataset sampling seed | 42 |
| Validation split seed | 314159 |
| Model seeds | 42, 2026, 15 |
| Training programs | 5,000 |
| Tuning programs | 500 |
| Held-out programs | 500 |
| Training/tuning/test schedules | 629,951 / 60,367 / 57,750 |
| Neural training | 20 epochs per architecture/seed |
| XGBoost | 2,000-round cap, tuning-only early stopping |
| Device | CPU |
| Checkpoint selection | Tuning program-weighted MAPE only |
| Paired bootstrap | 2,000 program resamples |
| Paired tests | Wilcoxon signed-rank; Holm adjustment across six model pairs within each seed and metric |

The 5,000/500/500 split is fixed across all models and seeds. The training, tuning, and test program identities are disjoint in the immutable source manifest. Each held-out prediction file contains exactly the same 57,750 unique `(program_name, schedule_index)` keys.

## Final metrics

Values are mean ± sample standard deviation across the three model seeds. Lower is better for MAPE and regret; higher is better for the other metrics.

| Model | MAPE (%) ↓ | Spearman ↑ | nDCG ↑ | nDCG@5 ↑ | nDCG@1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordered Transformer | **46.8658 ± 0.1185** | 0.5765 ± 0.0031 | 0.9083 ± 0.0009 | 0.7387 ± 0.0019 | 0.6901 ± 0.0057 |
| Orderless Transformer | 48.5115 ± 0.5768 | 0.5690 ± 0.0034 | 0.9066 ± 0.0003 | 0.7309 ± 0.0017 | 0.6774 ± 0.0036 |
| Recursive LSTM | 67.1056 ± 0.9515 | 0.2736 ± 0.0315 | 0.8304 ± 0.0062 | 0.5556 ± 0.0105 | 0.5147 ± 0.0134 |
| XGBoost | 75.8724 ± 0.2208 | **0.6384 ± 0.0034** | **0.9235 ± 0.0010** | **0.7716 ± 0.0026** | **0.7298 ± 0.0048** |

| Model | Top-1 optimal (%) ↑ | Mean regret (%) ↓ | Median regret (%) ↓ | P90 regret (%) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Ordered Transformer | 9.93 ± 0.42 | 104.33 ± 11.59 | 36.11 ± 1.22 | 210.82 ± 20.23 |
| Orderless Transformer | 8.93 ± 0.42 | 103.60 ± 0.77 | 38.42 ± 2.20 | 243.46 ± 10.56 |
| Recursive LSTM | 4.40 ± 1.00 | 1,369.05 ± 529.22 | 95.68 ± 3.00 | 1,099.17 ± 136.09 |
| XGBoost | **14.00 ± 1.11** | **96.91 ± 8.38** | **24.61 ± 1.48** | **185.25 ± 7.78** |

The per-seed metrics, per-program outputs, 95% bootstrap intervals, paired differences, raw Wilcoxon p-values, and Holm-adjusted p-values are retained in the final evaluation artifact. Across-seed standard deviations are based on only three seeds and are not population-level uncertainty estimates.

## Interpretation of the LSTM regret outliers

The LSTM's large mean regret is present in the archived per-program results and is not caused by duplicate identities or a failed artifact checksum. Schedule selection chooses the schedule with the highest predicted speedup and compares its measured execution time with the fastest measured schedule for that program.

The LSTM output contains 1,651 schedule targets at the configured 0.01 speedup floor in each seed's 57,750-schedule test set. The LSTM's selected schedule is at that floor for 10, 2, and 5 programs for seeds 42, 2026, and 15, respectively. The largest seed-42 outlier selects a schedule measured at 1.075955 seconds when the fastest schedule is 0.0003355 seconds, producing 320,601.94% regret. The corresponding seed-2026 and seed-15 maximum-regret examples also select very slow schedules.

These are genuine failures of the learned schedule ranking under the measured-time objective. They must remain in the reported metrics. Median and P90 regret are included to show the skew, but must not replace or conceal mean regret. The LSTM's lower-bound target clipping is also a limitation to discuss; it does not justify removing these programs after seeing test results.

## Inference/search interface scope

The existing `looper_search_interface/` is a standalone live-search adapter for the Recursive-LSTM checkpoint format. The frozen evaluation workflow successfully smoke-tested it with a real trained LSTM checkpoint. The Transformer and XGBoost models in this study are offline comparison/evaluation models; they are **not** currently deployable through this LSTM-only three-line C++ search adapter. Their use in live search would require separate architecture-specific adapters and feature pipelines. This boundary is now stated in the search-interface README so a user does not accidentally pass an incompatible checkpoint.

## Statistical analysis

The evaluation artifact contains 18 paired model comparisons: six unique model pairs for each of three seeds. Each pair has 500 matched program-level observations and seven metrics. The analysis uses 2,000 bootstrap resamples per paired metric and a Wilcoxon signed-rank test. Holm adjustment is applied to the six model-pair p-values separately within each seed and metric (21 correction families total).

The independent artifact audit checks the paired CSV identities, recomputes all 126 mean differences and bootstrap intervals, recomputes Wilcoxon p-values with the pinned SciPy version, and verifies every Holm adjustment. Do not interpret the three seeds as 1,500 independent test programs: the same 500 program identities are reused across seeds and models.

## Held-out exposure and limitations

**The held-out set is previously exposed and is not a fresh, untouched test set.** The same 500 test program identities and 57,750 schedule identities were evaluated in historical five-epoch pilots for all three architectures and all three model seeds. Ordered Transformer seed 42 was also evaluated in the original 20-epoch source run. Checkpoint selection in the 20-epoch experiments used tuning data only, and the held-out data was not used for training or early stopping; however, prior held-out metrics were generated and exposed. These results are comparable on the fixed benchmark, but they are not fresh unbiased generalization estimates. An independent new test set is required for external generalization claims.

Other limitations:

- Across-seed SD is estimated from three seeds only.
- The source workflow run `52015137615` ended cancelled overall. Its Ordered Transformer training and held-out evaluation steps completed and the source artifact uploaded; the LSTM portion was cancelled. Do not describe the overall source run as successful.
- Some duplicate same-seed training attempts have slightly different tuning scores. All duplicates remain preserved. Primary checkpoints are selected by earliest successful complete chronology, not by choosing the best score.
- The 10,000-program extension is deferred for this submission. The complete 5,000-program matrix already required nine separate 20-epoch CPU neural training runs, plus XGBoost and the matched evaluation. A 10,000-program extension would materially increase CPU runtime and is not needed to close the current four-model comparison. This is a scope decision, not a claim that 10,000 programs are technically impossible. No 10,000-program training run was performed.

## Artifact and provenance register

| Component | Run | Artifact | SHA-256 |
| --- | ---: | ---: | --- |
| Immutable common-data source | 52015137615 | 17950658034 | `835a37e23bbc319463075ca3cbf9932a07543475fbd3ad7d9f0b47362691e71b` |
| Final matched XGBoost | 52131160973 | 17985047007 | `9bbfa5cea30bf3109fdc59d491deb1ccbb11cd77fce5dfb0e6a61fbb7f5b1c1a` |
| XGBoost 1,000-round pilot | 52129493072 | 17983648654 | Preserved; cap-limited pilot |
| LSTM seed 15 | 52186854825 | 18013715706 | `54c2f94225842c4232d940e04cfa23c597ea83ee67fc33474bce728d5762512f` |
| Final held-out comparison | 52237659416 | 18026573899 | `6a6d5b2ced37265389af742caa407049211af49cb3609b38934880b0a46dce72` |

The nine primary neural checkpoints are:
- Ordered Transformer seed 42: source run `52015137615`, artifact `17950658034` (Ordered Transformer steps completed; overall source run cancelled).
- Ordered Transformer seed 2026: run `52095770206`, artifact `17976403961`.
- Ordered Transformer seed 15: run `52095779155`, artifact `17975619797`.
- Orderless Transformer seed 42: run `52052974942`, artifact `17957186814`.
- Orderless Transformer seed 2026: run `52095539748`, artifact `17974867319`.
- Orderless Transformer seed 15: run `52095549930`, artifact `17974708112`.
- Recursive LSTM seed 42: run `52052971903`, artifact `17959454596`.
- Recursive LSTM seed 2026: run `52095535380`, artifact `17975895339`.
- Recursive LSTM seed 15: run `52186854825`, artifact `18013715706`.

All nine neural histories contain 20 finite epochs. Transformer checkpoint epoch and tuning metadata, positional-encoding configuration, tensor finiteness, LSTM history/log/checkpoint consistency, and source provenance were audited. The seed-15 LSTM selected epoch 18 is inferred from history and the training loop because its state-dict-only checkpoint does not embed the selected epoch.

The final evaluation artifact contains 139 ZIP members: the 138 payload files listed in `SHA256SUMS`, plus the manifest itself. Its external digest matches GitHub artifact metadata and all ZIP CRCs pass. The separate XGBoost artifact has 19 internal payload files with complete checksum coverage; saved-model replay was performed by the frozen evaluation workflow against the immutable test split.

## Reproducibility and CI

- Frozen evaluation: [run 52237659416](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52237659416).
- Exact-head Python CI before the independent audit additions: [run 52237665781](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52237665781).
- Independent result-audit workflow: [run 52247911319](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52247911319) **passed** with SciPy 1.17.1. It verified the outer artifact digest, all 138 payload checksums, 12 prediction identity files, nine neural checkpoint audits, 18 paired comparisons, 126 paired metric tests, 2,000 bootstrap resamples per analysis, and all 21 Holm correction families. Its machine-readable audit report is preserved as artifact `18030718312`.
- PR #15 exact-head Python CI: [run `52248087273`](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52248087273) passed on commit `c0daf5a572c420714a2f230e7f7113f02b841602`. PR #16 exact-head Python CI: [run `52248147208`](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52248147208) passed on commit `162f496ccff1a938464a4d04396da1f3207f7480`.
- PR #15: https://github.com/SrihithKurelli/compiler-cost-model/pull/15
- PR #16: https://github.com/SrihithKurelli/compiler-cost-model/pull/16

## Repository completion — 2026-12-28

Both pull requests have been merged normally after the independent artifact/research audit and exact-head CI gates passed:

- PR #16 XGBoost baseline: merge commit `78cb7ffebbd9eda8cfffc85d514cf5875e520195`.
- PR #15 complete duration study: merge commit `9b1e7aea431d245dd7b2b80504b7d112d5ed1714`.
- PR #15 integration commit: `250ea08013cfbc5c57fc9579310433412ddfcab1`, with both PR #15 and PR #16 merge histories preserved as parents.
- Integrated PR #15 exact-head CI: run `52248706156`, passed.
- Post-merge main CI after PR #16: run `52248616062`, passed.
- Post-merge main CI after PR #15: run `52248861168`, passed.
- Independent pinned result audit: run `52247911319`, passed; report artifact `18030718312`.

The final main branch contains the matched XGBoost workflow and tests, the combined trainer (including tuning-history metadata and schedule identities), the complete three-seed/four-model evaluation, and the independent artifact-audit workflow. No force pushes, artifact deletions, or GPU work were performed.
