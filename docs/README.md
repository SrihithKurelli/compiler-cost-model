# Documentation guide

This directory contains the experiment records and reproducibility evidence for
LOOPerCostModel. The repository README is the public entry point; this page explains
which document to use for each task and distinguishes final evidence from historical logs.

## Recommended reading order

1. **[Final duration-study results](duration_study_final_results.md)** — authoritative
   summary of the completed 20-epoch, three-seed, four-model comparison. Use this for
   reported metrics, interpretation, statistical methods, artifact provenance, and
   limitations.
2. **[XGBoost matched 5,000-program record](xgboost_matched_5000_progress.md)** —
   detailed record of the matched XGBoost baseline, including the cap-limited pilot and
   the final early-stopped run. The final four-model results remain authoritative for
   cross-model comparisons.
3. **[Duration-study progress log](duration_study_progress.md)** — chronological
   engineering and experiment log. It intentionally retains recovery events, duplicate
   attempts, trigger corrections, and audit history; it is not intended to be read as a
   concise narrative report.
4. **[Training-duration recovery notes](training_duration_recovery.md)** — operational
   notes about recovery and interrupted training runs.
5. **[Historical matched-pilot report](experiments/matched-5000-seed42.md)** — earlier
   five-epoch pilot results, retained for provenance. Do not substitute these values for
   the final 20-epoch comparison.

## Final study at a glance

- Dataset: LOOPerSet v2.1, pinned revision `d97fc54`.
- Split: 5,000 training / 500 tuning / 500 held-out programs.
- Schedule counts: 629,951 training / 60,367 tuning / 57,750 held-out.
- Model seeds: 42, 2026, and 15.
- Models: Ordered Transformer, Orderless Transformer, Recursive LSTM, and XGBoost.
- Neural training: 20 epochs per architecture and seed; XGBoost uses tuning-only early
  stopping under a 2,000-round ceiling.
- Execution: CPU-only.
- Final frozen evaluation: [GitHub Actions run 52237659416](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52237659416).
- Independent result audit: [GitHub Actions run 52247911319](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/52247911319).

The final results document contains the complete metric tables and the exact artifact
checksums. Do not treat the same 500 programs across three seeds as 1,500 independent
test programs.

## Important interpretation and submission caveats

- **Previously exposed holdout:** the fixed 500-program / 57,750-schedule holdout was
  evaluated in earlier five-epoch pilots for all architecture/seed combinations.
  Ordered Transformer seed 42 was also evaluated in the earlier 20-epoch source run.
  Final checkpoint selection used tuning data only, but this is not a fresh untouched
  test set. Describe it as a previously exposed benchmark holdout.
- **No universal winner:** Ordered Transformer has the lowest mean MAPE; XGBoost has the
  strongest ranking metrics and top-1 optimal schedule selection.
- **LSTM regret outliers:** the extreme values are genuine model-selection failures and
  remain in the reported results. Do not remove or winsorize them.
- **Three seeds:** across-seed standard deviations are based on three seeds only.
- **Deployment boundary:** the live C++ search adapter currently serves Recursive-LSTM
  checkpoints only. Transformer and XGBoost are offline comparison models and need
  separate inference adapters before live deployment.
- **Scope:** a 10,000-program extension was deferred; no such run is claimed.
- **Source workflow caveat:** the common-source workflow run ended cancelled overall
  after the required Transformer/held-out work and artifact upload completed; the LSTM
  portion was cancelled. This is disclosed in the final experiment record.

## Reproduction and artifact handling

Use the pinned dataset revision and the exact split/artifact identities recorded in the
final results document. GitHub Actions artifacts are the authoritative location for
large checkpoints, predictions, manifests, and statistical outputs; they are not
duplicated in the Git repository. Preserve the original artifacts and their checksums.
Do not regenerate results and silently replace the canonical runs.

## Course submission report

The repository's experiment record is complete, but the course report is a separate
deliverable and should follow the instructor's required template. Once that template is
available, prepare the report from the final results record rather than copying the
chronological progress log.
