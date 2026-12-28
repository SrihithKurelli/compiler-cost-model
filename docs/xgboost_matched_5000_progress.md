# Matched 5,000-program XGBoost baseline — progress log

Last audited: 2026-12-27 UTC. This is an experiment log, not the final four-model comparison.

## Immutable source and identity audit

- Source Actions run/artifact: `52015137615` / `17950658034`
- Dataset revision: `d97fc54`
- Dataset sampling seed: `42`
- Validation split seed: `314159`
- Model seeds: `42, 2026, 15`
- Device: CPU
- Program counts: 5,000 train / 500 tune / 500 held-out test
- Common schedule counts: 629,951 train / 60,367 tune / 57,750 test

The matched workflow uses the exact common-data JSONL files from the immutable source artifact. `identity_manifest.json` records the SHA-256 of each split file, sorted program-name hashes, per-program schedule identity digests, schedule counts, and cross-split overlap. All three split overlaps are zero; each split has the expected number of programs and each program has one identity schedule with no duplicate schedule keys.

## 1,000-round matched run (cap-limited pilot)

- Actions run: `52129493072`
- Artifact: `17983648654`
- Artifact ZIP SHA-256: `71e5309134ea5e05b3e0bef44a69def357f5ca73f8d03f67b3d608555826b8f3`
- The artifact's internal `SHA256SUMS` entries all verify.
- It contains 500 program-metric rows and 57,750 schedule-prediction rows for each seed.

| Seed | Best iteration (zero-based) | Best tuning program-weighted MAPE | Held-out MAPE | Spearman | nDCG | nDCG@5 | nDCG@1 | Top-1 optimal | Mean regret | Median regret | P90 regret |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 999 | 76.5938% | 76.2698% | 0.6352 | 0.9227 | 0.7712 | 0.7310 | 14.2% | 91.30% | 24.74% | 176.09% |
| 2026 | 998 | 76.3439% | 76.0430% | 0.6381 | 0.9236 | 0.7729 | 0.7279 | 13.6% | 94.05% | 24.16% | 189.12% |
| 15 | 883 | 76.7704% | 76.1271% | 0.6349 | 0.9224 | 0.7687 | 0.7247 | 12.8% | 106.28% | 26.27% | 190.35% |

Two of three seeds selected the last permitted boosting round (999 and 998). That is evidence the 1,000-round cap may be binding; this run is therefore a **cap-limited pilot**, not the final baseline for the paper comparison. Its held-out metrics are retained for provenance but must not be used as the final XGBoost comparison.

The existing trainer passes only the tuning DMatrix to XGBoost's evaluation list; held-out data is used for prediction and final metrics after model selection. The regression test explicitly checks that only the tuning split is supplied to early stopping.

## Final-run correction

The matched workflow has been updated to:
- pin the recorded software environment (Python 3.11, PyTorch 2.16.0+cpu, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.2.0);
- run all three model seeds with a 2,000-round ceiling and 100-round early-stopping patience;
- save the per-iteration tuning program-MAPE curve and explicitly record whether the round cap was reached;
- preserve the 1,000-round pilot artifact unchanged.

The extended run is intentionally not triggered until the updated tests pass on the current PR head. If any seed again reaches the round cap, the final baseline will remain cap-limited and the ceiling will need a further tuning-only extension before final reporting.

## Interpretation

XGBoost's 1,000-round pilot results are schedule-level predictions summarized as equal-weighted program metrics. Per-program training weights sum to one per program, so programs with more compatible schedules do not dominate training. The old 1,000-training-program XGBoost pilot remains historical and is not interchangeable with this matched 5,000/500/500 experiment.


## Final 2,000-round matched run

- Actions run: `52131160973`
- Artifact: `17985047007`
- Artifact ZIP SHA-256: `9bbfa5cea30bf3109fdc59d491deb1ccbb11cd77fce5dfb0e6a61fbb7f5b1c1a`
- All 19 entries in the embedded `SHA256SUMS` file verify.
- Runtime metadata: Python 3.11.18, PyTorch 2.16.0+cpu, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.2.0.
- All three seeds completed early stopping before the 2,000-round ceiling. The tuning history length, selected iteration, best tuning score, and saved model were independently checked.

| Seed | Best iteration (zero-based) | Best tuning program-weighted MAPE | Round cap reached? |
|---:|---:|---:|---|
| 42 | 1,271 | 76.3590% | No |
| 2026 | 1,326 | 75.9964% | No |
| 15 | 883 | 76.7704% | No |

### Final held-out metrics

| Metric | Seed 42 | Seed 2026 | Seed 15 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| MAPE (%) ↓ | 75.7356 | 75.7546 | 76.1271 | 75.8724 ± 0.2208 |
| Spearman ↑ | 0.6386 | 0.6417 | 0.6349 | 0.6384 ± 0.0034 |
| nDCG ↑ | 0.9237 | 0.9244 | 0.9224 | 0.9235 ± 0.0010 |
| nDCG@5 ↑ | 0.7724 | 0.7737 | 0.7687 | 0.7716 ± 0.0026 |
| nDCG@1 ↑ | 0.7307 | 0.7341 | 0.7247 | 0.7298 ± 0.0048 |
| Top-1 optimal (%) ↑ | 15.0 | 14.2 | 12.8 | 14.0 ± 1.1 |
| Mean regret (%) ↓ | 94.32 | 90.13 | 106.28 | 96.91 ± 8.38 |
| Median regret (%) ↓ | 24.10 | 23.45 | 26.27 | 24.61 ± 1.48 |
| P90 regret (%) ↓ | 189.12 | 176.29 | 190.35 | 185.25 ± 7.78 |

Each seed has 500 unique program-level metric rows and 57,750 schedule-level predictions. The identity manifest confirms zero train/tuning/test program overlap, 5,000 / 500 / 500 programs, 629,951 / 60,367 / 57,750 common schedules, one identity schedule per program, and zero duplicate schedule keys. The split-file SHA-256 values match the immutable source artifact. The test program-name digest is `df05a27a83e5a9bbe6682175caac022616fcc40ad412ab1098d8d2aacc176426`.

The 1,000-round pilot is retained as a cap-limited diagnostic. The 2,000-round run is the primary matched XGBoost result because all seeds selected a best iteration before the cap and the saved tuning curves independently confirm the selected iteration. Held-out metrics were generated after tuning-only early stopping; they did not affect round selection. The fixed holdout was previously evaluated in historical five-epoch pilots, so these are comparative results on a previously exposed benchmark set, not fresh generalization estimates.

## Completed four-model 20-epoch comparison

The final matched XGBoost result above was subsequently evaluated alongside Ordered Transformer, Orderless Transformer, and Recursive LSTM in the frozen three-seed, 20-epoch study.

- Frozen evaluation run: [52237659416](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52237659416)
- Evaluation artifact: `18026573899`
- Outer SHA-256: `6a6d5b2ced37265389af742caa407049211af49cb3609b38934880b0a46dce72`
- Independent pinned SciPy 1.17.1 audit: [run 52247911319](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52247911319), passed; audit report artifact `18030718312`.

Across the three seeds, XGBoost achieved mean Spearman 0.6384 ± 0.0034, nDCG 0.9235 ± 0.0010, nDCG@5 0.7716 ± 0.0026, nDCG@1 0.7298 ± 0.0048, and top-1 optimal selection 14.00% ± 1.11%. Its mean MAPE was 75.8724% ± 0.2208 and mean regret 96.91% ± 8.38%. Ordered Transformer achieved the lowest mean MAPE at 46.8658% ± 0.1185; therefore XGBoost should be described as strongest on ranking and top-1 selection, not as the universal winner.

The independent audit verified the outer artifact digest, all 138 internal payload checksums, all 12 prediction identity files, nine neural checkpoint audits, 18 paired comparisons, 126 paired metric tests, 2,000 bootstrap resamples per analysis, and all 21 Holm correction families. The three-seed results use the same fixed 500 held-out program identities and 57,750 schedule identities per seed.

**Holdout disclosure:** this fixed test set was already evaluated in historical five-epoch pilots for every architecture and seed. Ordered Transformer seed 42 was also evaluated in the 20-epoch source run. The 20-epoch checkpoint selection used tuning-only MAPE, but the benchmark is not untouched or a fresh unbiased generalization set.

The 10,000-program extension is deferred for this submission. The full 5,000-program comparison is complete; a larger experiment is a separate scalability question and would materially increase CPU runtime.

## Repository completion

PR #16 was merged normally at `78cb7ffebbd9eda8cfffc85d514cf5875e520195`. The full duration-study PR #15 was then merged at `9b1e7aea431d245dd7b2b80504b7d112d5ed1714`. Its integrated branch retained the XGBoost workflow, identity-manifest generator, tests, tuning-history metadata, and exact schedule-index output.

The integrated PR #15 CI passed in run `52248706156`. Post-merge main CI passed after PR #16 in run `52248616062` and after PR #15 in run `52248861168`. The independent pinned SciPy 1.17.1 result audit passed in run `52247911319`; report artifact `18030718312` is preserved.
