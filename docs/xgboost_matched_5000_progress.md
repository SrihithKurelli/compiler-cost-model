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
