# 5,000-program matched evaluation (seed 42)

## Run provenance

- GitHub Actions run: [#15 — final 5,000-program matched evaluation](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51912510052)
- Artifact: `looperset-matched-comparison-run-51912510052` (42 files; 36,003,860 bytes; retained until 2027-01-25)
- Experiment commit: `bcaf72896a0238ac38a5f14f0091ef40a3d23db2`
- Dataset: `Mascinissa/LOOPerSet`, revision `d97fc54`, license CC-BY-4.0
- Configuration: 5,000 training programs, 1,000 candidate validation programs, seed 42, five epochs, CPU
- Runtime: Python 3.11.18, PyTorch 2.16.0+cpu, GitHub-hosted Linux runner

A second matched run used the same sampled training, tuning, and held-out programs with model seed 2026. Its full artifact is available from [Actions run #17](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51930887261). Both completed runs passed the compatibility and common-dataset checks.

The 1,000 candidate validation programs were split by program into 500 tuning programs and 500 held-out test programs. The test set was not used for checkpoint selection. All models were evaluated on the same held-out programs and common accepted schedules.

## Data and compatibility audit

| Partition | Programs | Common schedules | Use |
|---|---:|---:|---|
| Training | 5,000 | 629,951 | Parameter fitting |
| Tuning | 500 | 60,367 | Checkpoint selection |
| Held-out test | 500 | 57,750 | Final evaluation |

All 5,000 training programs, 500 tuning programs, and 500 test programs had valid templates. Each partition retained all identity schedules. There were zero unexpected compatibility errors. The LSTM rejected 48 training schedules and 5 tuning schedules; the common-dataset builder excluded those schedules from both models. No test schedules were rejected.

## Held-out test results

Metrics below are program-level means over the 500 held-out programs. Lower MAPE and regret are better; higher ranking metrics and top-1 optimal rate are better.

| Metric | Ordered Transformer | Recursive LSTM | Orderless Transformer |
|---|---:|---:|---:|
| MAPE (%) ↓ | **49.68** | 86.74 | 50.28 |
| Spearman correlation ↑ | 0.4800 | 0.1241 | **0.5127** |
| nDCG ↑ | 0.8683 | 0.7944 | **0.8866** |
| nDCG@5 ↑ | 0.6287 | 0.4790 | **0.6924** |
| nDCG@1 ↑ | 0.5539 | 0.4414 | **0.6419** |
| Top-1 optimal (%) ↑ | 6.2 | 3.2 | **7.4** |
| Mean regret (%) ↓ | 395.71 | 802.98 | **171.93** |

Because regret is strongly right-skewed, the median and 90th percentile are also important:

| Regret statistic (%) | Ordered Transformer | Recursive LSTM | Orderless Transformer |
|---|---:|---:|---:|
| Median regret | 75.92 | 148.21 | **44.57** |
| 90th percentile regret | 810.17 | 2,175.99 | **349.73** |

These distributional statistics were recomputed directly from the 500 per-program prediction CSVs in the run artifact.

### Ordered Transformer versus recursive LSTM

The paired comparison covers the same 500 programs. The ordered Transformer improved every reported metric:

- MAPE difference (Transformer − LSTM): −37.06 percentage points; bootstrap 95% CI [−39.88, −34.04].
- Spearman difference: +0.3559; 95% CI [0.3210, 0.3905].
- nDCG difference: +0.07385; 95% CI [0.06558, 0.08222].
- nDCG@5 difference: +0.14972; 95% CI [0.12904, 0.17054].
- nDCG@1 difference: +0.11254; 95% CI [0.08748, 0.13841].
- Top-1 optimal difference: +3.0 percentage points; 95% CI [+0.4, +5.6].
- Mean regret difference: −407.27 percentage points; 95% CI [−622.32, −140.90].

The paired analysis used 10,000 program-level bootstrap resamples and Wilcoxon signed-rank tests. The confidence intervals are reported to show the magnitude and uncertainty of the paired mean differences.

### Ordered versus orderless Transformer

The orderless model removes positional encoding, making its transformation-token representation permutation-invariant. On this held-out sample, it achieved better Spearman, nDCG, nDCG@5, nDCG@1, and mean regret than the ordered Transformer. Its MAPE was 50.28% versus 49.68% for the ordered model.

For this paired comparison, the bootstrap 95% CI for the MAPE mean difference (ordered − orderless) was [−1.504, +0.353], which includes zero. The orderless model's ranking improvements had confidence intervals excluding zero. The top-1 optimal difference was not conclusive (95% CI [−3.4, +1.0] percentage points). Mean regret favored the orderless model (ordered − orderless difference +223.78 percentage points; 95% CI [+92.30, +450.85]).

## Interpretation and limitations

1. **The Transformer is a stronger baseline than the recursive LSTM in this 5,000-program run.** The paired results show substantially better numerical prediction and schedule ranking on the same held-out programs.
2. **The order ablation is objective-dependent.** Removing positional information improved ranking metrics and regret in this run, while numerical MAPE remained similar. This does not establish that order is generally unimportant; the result should be tested across additional seeds and datasets.
3. **The result is still a pilot.** It uses one training seed, five epochs, and 500 held-out programs. It is not a multi-seed estimate of generalization.
4. **Mean regret is highly skewed.** It is accompanied by median and P90 regret in the run logs; avoid interpreting the mean alone as a typical per-program loss.
5. **The XGBoost comparison is not included in this table.** The existing XGBoost pilot used a separate 1,000-program protocol and must not be presented as if it were evaluated on this 5,000-program run's identical held-out set.

## Two-seed replication summary

The seed-2026 run completed all three model pipelines successfully. It used the same 5,000 training programs, 500 tuning programs, and 500 held-out test programs as seed 42. The program names in the held-out test per-program CSVs match across the two completed runs.

The table reports the mean and sample standard deviation of the two run-level program means. These are **two-seed pilot summaries**, not a stable estimate of performance across training randomness.

| Metric | Ordered Transformer | Recursive LSTM | Orderless Transformer |
|---|---:|---:|---:|
| MAPE (%) ↓ | 50.17 ± 0.69 | 86.53 ± 0.30 | 50.30 ± 0.03 |
| Spearman correlation ↑ | 0.4949 ± 0.0211 | 0.1402 ± 0.0228 | 0.4983 ± 0.0203 |
| nDCG ↑ | 0.8728 ± 0.0064 | 0.7986 ± 0.0058 | 0.8779 ± 0.0123 |
| nDCG@5 ↑ | 0.6387 ± 0.0141 | 0.4875 ± 0.0120 | 0.6620 ± 0.0429 |
| nDCG@1 ↑ | 0.5688 ± 0.0211 | 0.4478 ± 0.0091 | 0.6071 ± 0.0492 |
| Top-1 optimal (%) ↑ | 7.00 ± 1.13 | 3.20 ± 0.00 | 7.00 ± 0.57 |
| Mean regret (%) ↓ | 325.16 ± 99.78 | 744.93 ± 82.09 | 216.12 ± 62.48 |

Across both completed seeds, the ordered Transformer outperformed the recursive LSTM on every listed metric. The orderless Transformer had slightly better two-seed mean ranking metrics and lower mean regret than the ordered Transformer, while MAPE was similar. However, the direction of some orderless-versus-ordered differences changed between seeds, so this is not conclusive evidence that removing positional encoding is better.

### Seed-15 replication status

The seed-15 workflow was attempted twice. Both attempts completed data preparation, compatibility audits, common-dataset construction, and Transformer training/evaluation, but the hosted runner was shut down during LSTM feature preparation for the tuning split. The retry log explicitly reports that the runner received a shutdown signal; it does not report a Python exception or model-training error. No complete seed-15 artifact was produced, so seed 15 is excluded from the table above.

Do not interpret the interrupted seed-15 run as a model failure. A further attempt should be made only after deciding how to mitigate or avoid the hosted-runner interruption; do not silently treat partial outputs as a completed replication.

## Reproducibility

The GitHub Actions artifact contains the experiment metadata, split manifest, compatibility audit CSV/JSON files, common train/tuning/test datasets, model checkpoints, training histories, predictions, per-program metrics, and paired comparison outputs.

The exact artifact can be downloaded from the [Actions run page](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51912510052). The run's artifact retention period is 30 days from 2026-12-26.

## Next experimental step

Before increasing the dataset to 10,000 programs, complete at least one more successful 5,000-program training-seed replication and compare paired per-program metrics across seeds. Keep the same sampled programs, partitions, compatibility rules, and epoch budget. The interrupted seed-15 attempts do not count as replications. Only after replication and resource profiling should the project consider a 10,000-program run. The current workflow supports at most 5,000 training programs.
