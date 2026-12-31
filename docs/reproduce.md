# Reproduce the paper

## Tables and figures

The scores of all models are in [`results/`](../results), so the tables and figures need no training.

```bash
pip install -e ".[benchmark,test]"
python paper/tables.py                   # Tables 1, 5 and 8 to 12
python paper/figures/fig4_results.py     # one script per figure, output in paper/figures/out/
pytest                                   # checks the method and compares the tables with the printed numbers
```

There are scripts for Figures 2 and 4 to 8. Figures 1 and 3 are diagrams. The figures use the font Liberation Serif, and another Times-like font takes its place if it is missing.

## Train and evaluate from scratch

The commands below run one of the 66 settings, PaD-TS on Van der Pol trajectories of length 48. All of them belong in the root folder of the repository. The experiments used PyTorch 2.14.1.

```bash
bash benchmark/get_public_code.sh                                     # Diffusion-TS, PaD-TS and TransFusion
python benchmark/data.py vdp48                                        # the data set
python benchmark/run.py prepare --data vdp48                          # the C-FID encoder
python benchmark/train.py --data vdp48 --family pad_ts --seed 5101    # one model
python benchmark/run.py check --data vdp48 --family pad_ts --seed 5101
python benchmark/run.py test --data vdp48 --family pad_ts --seed 5101
```

`check` applies the self-check on validation data, and `test` scores every sampler on test data. After all runs, `collect` writes the CSV files and `tables.py` reads them.

```bash
python benchmark/run.py collect --out my_results
python paper/tables.py heldout --results my_results
```

Each study has a configuration in [`benchmark/configs/`](../benchmark/configs) with its training seeds, sampling seeds and samplers. Pass it with `--config`.

| Configuration | Models | Content | In the paper |
|---|---:|---|---|
| `heldout.json` | 110 | UniPC, FMC and FMC<sup>+</sup> on newly trained models (the default) | Tables 1 and 12, Figure 4a |
| `benchmark.json` | 198 | All solvers, and FMC with 20, 12 and 8 evaluations | Tables 1 and 11, Figures 2, 4 and 5 |
| `corrections.json` | 198 | 148 configurations of six training-free corrections | Table 5, Figure 6 |
| `ablation.json` | 42 | Variants of the calibration | Table 10, Figure 7 |
| `published.json` | 24 | The data sets of the PaD-TS and TransFusion papers | Tables 8 and 9, Figure 8 |

We do not host the trained models. A retrained model differs slightly between GPUs, so its scores will be close to ours and not equal.

## Data sets

`benchmark/data.py` builds the eleven data sets. Seven are synthetic and come from fixed seeds. Tiselac, Crop, InsectSound and Ford are downloaded from the UCR and UEA archive by `sktime`. No data are stored in this repository.

The data of the PaD-TS and TransFusion papers have their own script.

```bash
python benchmark/published.py data --air AirQualityUCI.csv
```

Stocks and Energy come with the PaD-TS code. Air quality needs `AirQualityUCI.csv` from the [UCI repository](https://archive.ics.uci.edu/dataset/360/air+quality), and MuJoCo needs the package `dm_control`. For these models, `published.py test` takes the place of `run.py test`.

```bash
python benchmark/run.py prepare --data pad_stocks
python benchmark/train.py --data pad_stocks --family pad_ts --seed 4101
python benchmark/run.py check --data pad_stocks --family pad_ts --seed 4101 --config benchmark/configs/published.json
python benchmark/published.py test --data pad_stocks --family pad_ts --seed 4101
```

## Public code

The benchmark uses the following code at fixed commits. This repository contains none of it.

| Project | License | Used for |
|---|---|---|
| [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) | MIT | Model and training loop, and its copy of the [TS2Vec](https://github.com/zhihanyue/ts2vec) encoder (MIT) |
| [TransFusion](https://github.com/fahim-sikder/TransFusion) | Apache 2.0 | Models, data loaders and metrics |
| [PaD-TS](https://github.com/wmd3i/PaD-TS) | none stated | Model, loss, data loaders and metrics |

## Relation to the original experiments

This repository is a cleaned version of the code behind the paper. We compared the two versions directly. The data sets are identical, the first training updates give identical weights in all six families, and the samples agree up to single-precision rounding.

The Diffusion-TS models on Sines, Stocks, ETTh, MuJoCo, Energy and fMRI (Table 6) are the one study without a script here. Their scores are in `results/diffusion_ts_data_sets.csv`.
