# 5,000-program matched evaluation — historical five-epoch pilot


> **Held-out exposure disclosure:** this report contains historical test-set metrics. The three pilot artifacts (model seeds 42, 2026, and 15) each include test predictions and per-program metrics for all three architectures. The 500 test program identities and 57,750 schedule identities are identical across the pilots and match the fixed identities later used by the 20-epoch duration study. These results were not used for checkpoint selection, but the benchmark holdout has been evaluated and is not untouched. Do not describe subsequent 20-epoch test metrics as fresh unbiased generalization estimates.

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

## Three-seed replication summary

Three matched 5,000-program runs completed successfully (model seeds 42, 2026, and 15). All use LOOPerSet revision `d97fc54`, dataset sampling seed 42, five epochs, 5,000 training programs, 500 tuning programs, and 500 held-out test programs. The per-program test IDs were checked across all three artifacts and are identical (500 programs for each model in each run).

The table reports the mean and sample standard deviation across the three run-level means (not a pooled 1,500-program estimate).

| Metric | Ordered Transformer | Recursive LSTM | Orderless Transformer |
|---|---:|---:|---:|
| MAPE (%) ↓ | 50.51 ± 0.77 | 85.48 ± 1.84 | 50.22 ± 0.15 |
| Spearman correlation ↑ | 0.4902 ± 0.0170 | 0.1655 ± 0.0467 | 0.4886 ± 0.0221 |
| nDCG ↑ | 0.8716 ± 0.0049 | 0.8042 ± 0.0107 | 0.8747 ± 0.0104 |
| nDCG@5 ↑ | 0.6352 ± 0.0117 | 0.4986 ± 0.0210 | 0.6523 ± 0.0347 |
| nDCG@1 ↑ | 0.5710 ± 0.0154 | 0.4584 ± 0.0194 | 0.5923 ± 0.0432 |
| Top-1 optimal (%) ↑ | 7.67 ± 1.40 | 3.80 ± 1.04 | 6.67 ± 0.70 |
| Mean regret (%) ↓ | 318.16 ± 71.59 | 705.10 ± 90.16 | 257.23 ± 83.81 |

Across all three seeds, the ordered Transformer outperformed the recursive LSTM on every listed mean metric. The orderless Transformer had lower mean MAPE and better mean ranking metrics/regret than the ordered Transformer, but the differences are small for some metrics and seed-level variation remains. In particular, the orderless model's Spearman and top-1 means do not exceed the ordered model's; therefore, do not claim a universal ranking win for the ablation.

### Seed-15 replication

The retry [run #18](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51969564854) completed successfully on the pinned Ubuntu 24.04 runner. All 25 substantive workflow steps passed, including common-data preparation, compatibility audits, all three model trainings/evaluations, paired comparisons, summary generation, and artifact upload. Its artifact, `looperset-matched-comparison-run-51969564854`, contains 42 files (36,019,189 bytes; artifact ID 17927242190; retained until 2027-01-25).

The seed-15 artifact confirms 5,000 training programs (629,951 common schedules), 500 tuning programs (60,367 common schedules), and 500 held-out test programs (57,750 common schedules). All programs had valid templates, all identity schedules were retained, no unexpected compatibility errors occurred, and no test schedules were rejected. LSTM schedule rejections were 48 in training and 5 in tuning, and those schedules were excluded from both models' common datasets. The metadata confirms dataset sampling seed 42, model seed 15, five epochs, dataset revision `d97fc54`, CPU, Python 3.11.18, and PyTorch 2.16.0+cpu.

This successful retry supersedes the earlier interrupted attempts. The previous runner shutdown was an infrastructure interruption, not evidence of a model failure. The new run completed without that interruption.

## Reproducibility

The GitHub Actions artifact contains the experiment metadata, split manifest, compatibility audit CSV/JSON files, common train/tuning/test datasets, model checkpoints, training histories, predictions, per-program metrics, and paired comparison outputs.

The seed-42, seed-2026, and seed-15 artifacts are available from their respective [Actions run pages](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51912510052), [seed-2026 run](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51930887261), and [seed-15 run](https://github.com/SrihithKurelli/compiler-cost-model/actions/runs/51969564854). Artifacts are retained until 2027-01-25.

## Next experimental step

The three successful 5,000-program replications now provide a useful training-seed sensitivity check on the same held-out programs. A 10,000-training-program experiment is not required to support the current claims, which are explicitly limited to this 5,000-program pilot. Consider 10,000 only if a separate scalability or larger-training-set research question is adopted; first extend the workflow's supported configurations and profile memory/runtime. The current matched workflow supports at most 5,000 training programs.


### Paired comparison across the three seeds

To complement the per-seed analyses, per-program metrics were first averaged across the three training seeds for each of the same 500 held-out program IDs. A paired bootstrap then resampled those 500 programs (10,000 resamples) to estimate confidence intervals for the mean model differences. Differences below are **Ordered Transformer minus comparator**; negative MAPE/regret and positive ranking/top-1 differences favor the ordered Transformer.

| Metric | Ordered − LSTM | 95% paired bootstrap CI | Ordered − Orderless | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| MAPE (percentage points) | −34.97 | [−37.73, −31.95] | +0.30 | [−0.35, +1.01] |
| Spearman | +0.3246 | [+0.2932, +0.3560] | +0.0015 | [−0.0074, +0.0101] |
| nDCG | +0.06735 | [+0.05976, +0.07512] | −0.00309 | [−0.00556, −0.00061] |
| nDCG@5 | +0.13666 | [+0.11775, +0.15601] | −0.01705 | [−0.02653, −0.00757] |
| nDCG@1 | +0.11265 | [+0.09062, +0.13433] | −0.02123 | [−0.03298, −0.00956] |
| Top-1 optimal (percentage points) | +3.87 | [+1.87, +5.87] | +1.00 | [−0.13, +2.13] |
| Mean regret (percentage points) | −386.93 | [−532.65, −240.30] | +60.93 | [+31.09, +97.46] |

This paired analysis treats the program as the resampling unit and averages its metric over the three seeds before resampling. It therefore estimates paired differences on this fixed 500-program test set while incorporating the three observed training runs; it is not a claim of independent generalization across datasets or program populations. With only three training seeds, seed-level uncertainty remains imprecisely estimated. The ordered Transformer is clearly ahead of the LSTM on this matched sample. The ordered-versus-orderless comparison is mixed: orderless has better mean nDCG metrics and lower mean regret, while MAPE and Spearman differences are not distinguishable from zero by these intervals; top-1 difference is also inconclusive.
