# Scores

Lower is better for every score except `bootstrap_share`. `paper/tables.py` rebuilds the tables of the paper from these files.

| File | One row per | Content |
|---|---|---|
| `benchmark_runs.csv` | model, sampling seed and sampler | 198 benchmark models on test data |
| `benchmark_check.csv` | model and calibrated sampler | The self-check of these models on validation data |
| `heldout_runs.csv`, `heldout_check.csv` | the same | 110 held-out models |
| `corrections_selected.csv` | model and correction | The configuration that the self-check picks for each of six training-free corrections |
| `corrections_all_configurations.csv` | setting and configuration | Test C-FID of all 330 configurations |
| `ablation.csv` | setting and variant | Mean C-FID on the 42 development models |
| `published_benchmarks.csv` | setting and sampler | Data sets and metrics of the PaD-TS and TransFusion papers |
| `diffusion_ts_data_sets.csv` | data set and sampler | Diffusion-TS on the six data sets of its paper. The corrections use the first 148 configurations |
| `data_sets.csv` | data set | Sizes, and the C-FID between training and test data |
| `figures.json` | | The values drawn in Figures 2 and 4 to 8 |

**Samplers.** `ddim_full` and `ancestral` visit all noise levels. The number in the other names counts network evaluations. `fmc_20` calibrates the states of UniPC, `final_20` applies the final map alone, and `fmc_final_20` does both. These three calibrate every model. FMC and FMC<sup>+</sup> in the paper apply the self-check on top, which `paper/tables.py` does with the `_check` files.

**Configurations of the corrections.** We first compared 148 configurations and then added 182 with wider parameter ranges (`added` is 1). `corrections_all_configurations.csv` has two scores:

- `cfid` is the mean test C-FID over three models and three sampling seeds. It is empty for added configurations that did not run on all of them.
- `cfid_screen` is the mean test C-FID of the 4,096 screening samples of the three models, for added configurations only. It decides which of them also run for the oracle, at most three per correction and setting. The self-check does not use it.

Version 1 of the paper on arXiv compares the first 148 configurations. Its result files are at commit [`bee140d`](https://github.com/lixus7/FMC/tree/bee140d/results).

**Columns of the run files**

| Column | Meaning | Compared with |
|---|---|---|
| `cfid` | Context-FID | test data |
| `mean_shift` | Root mean square shift of the mean profile, in standard deviations | training data |
| `band_power_error` | Mean absolute log ratio of the power in four frequency bands | training data |
| `high_frequency_power` | Absolute difference in the power of the highest band | test data |
| `autocorrelation` | Mean absolute error over the first five lags | test data |
| `marginal_w1` | Wasserstein-1 distance of single values | test data |
| `cross_correlation` | Error of the correlations between channels | test data |
| `discriminative`, `discriminative_large` | Accuracy above chance of a GRU classifier, and of a larger one | test data |
| `predictive` | Error of a forecaster trained on generated data | test data |
| `equation_residual` | Residual of the Van der Pol or Lorenz equations | the equations |
| `zero_fraction` | Share of exact zeros in the sparse channel of Spikes-48. Training data have 0.787 | |

In the `_check` files, `cfid_unipc` and `cfid` are the validation scores of the solver without and with calibration, and `bootstrap_share` is the share of 200 bootstrap replicates in which the calibrated samples are closer.
