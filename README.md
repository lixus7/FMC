<div align="center">

<h1>More Steps Do Not Help</h1>

<h3>Overcoming Sampling Bias in Time-Series Diffusion Models</h3>

<p>
<a href="https://arxiv.org/abs/2612.50395">Paper</a> &nbsp;·&nbsp;
<a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
<a href="#use-it-with-your-model">Your model</a> &nbsp;·&nbsp;
<a href="#results">Results</a> &nbsp;·&nbsp;
<a href="docs/reproduce.md">Reproduce the paper</a> &nbsp;·&nbsp;
<a href="#citation">Citation</a>
</p>

<img src="assets/overview.png" width="100%" alt="The full-length sampler and a fast solver lose the same power on insect recordings. FMC fits mean shifts and power gains once and restores the power with the same fast solver.">

</div>

<br>

**Forward-marginal calibration (FMC) makes a 20-step sampler for time-series diffusion models closer to real data than the full sampler with hundreds of steps.** It needs no retraining and no extra network evaluation per sample.

A 20-step solver already matches the full-length sampler, yet in four of six model families both miss the mean and the power spectrum of real data. The main reason is that the sampling states drift away from the noised training data. The forward process gives the exact mean and spectrum of these noised data, so FMC steers the states back to them.

## Quick start

```bash
git clone https://github.com/lixus7/FMC.git
cd FMC
pip install -e .
python examples/quickstart.py
```

The example trains a small network and calibrates it on a CPU in a few minutes. It ends with a table like this one.

```text
                    NFE  Distance   Power  Spectral error  Mean shift
Full-length DDIM    500     21.02    0.80           0.125       0.014
UniPC                20     20.97    0.80           0.137       0.015
UniPC + FMC          20     13.07    0.99           0.039       0.015
UniPC + FMC+         20     13.00    1.00           0.018       0.015
Real data                    0.48    1.00           0.013       0.009
```

NFE is the number of network evaluations per sample. The distance to test data should be low, and the power should be 1.

## Use it with your model

FMC needs the network, its noise schedule and the training data.

```python
from fmc import FMC

sampler = FMC(network, alphas_cumprod, train, prediction="x0", steps=20)
sampler.fit()               # once per model
x = sampler.sample(4096)    # (4096, length, channels)
```

- `network(x, t)` takes states of shape `(n, length, channels)` and integer noise levels, in evaluation mode. Set `prediction` to `"x0"`, `"eps"` or `"v"`.
- `train` holds the training sequences in the scale of the network. The default clamps samples to `[-1, 1]`, and `clamp=None` switches this off.

A model that is already accurate needs no calibration. The self-check therefore compares the samples with validation data and keeps the best of UniPC, FMC and FMC<sup>+</sup>, which also corrects the final output.

```python
report = sampler.self_check(val, features)    # features(x) returns one vector per sequence
x = sampler.sample(4096)                      # uses the sampler that the check has chosen
```

[docs/models.md](docs/models.md) connects Diffusion-TS, PaD-TS and TransFusion and explains all options.

## How it works

<img src="assets/method.png" width="100%" alt="FMC applies stored affine maps before each network evaluation and after the corrector of UniPC. The maps are fitted once on a pilot batch, and a self-check selects UniPC, FMC or FMC+.">

1. The training data and the noise schedule give the exact mean and power of the noised data at every level.
2. A pilot batch runs through the solver once. At every step, an affine map moves its mean and the power of each frequency to these targets.
3. The maps are frozen. New samples pass through the same maps, so each sample depends on its own noise alone.

The method is about 400 lines of PyTorch in [`fmc/`](fmc).

## Results

Context-FID (C-FID) measures the distance between generated and real sequences, and lower is better. The table shows geometric means over eleven data sets, relative to real data, which score 1. The full-length sampler takes 250 to 1000 network evaluations, and UniPC and FMC take 20.

| Model family | Full length | UniPC | FMC | FMC against UniPC |
|---|---:|---:|---:|---:|
| Diffusion-TS | 5.71 | 5.48 | **2.28** | −58% |
| TransFusion (v) | 6.97 | 7.02 | **2.03** | −71% |
| PaD-TS | 17.95 | 17.38 | **6.04** | −65% |
| TransFusion (x0) | 27.39 | 26.07 | **7.03** | −73% |
| Convolutional net | 1.61 | **1.60** | **1.60** | 0% |
| DDPM Transformer | 2.22 | 2.25 | **2.00** | −11% |
| All families | 6.42 | 6.31 | **2.93** | −54% |

On 110 models that we trained after the design was fixed, FMC<sup>+</sup> lowers the C-FID of UniPC by 59%.

<img src="assets/results.png" width="100%" alt="FMC+ on 66 held-out settings, FMC against the full-length sampler, and the self-check on validation against test data.">

**Where to expect less**

- The convolutional net and the DDPM Transformer are already close to real data, so the self-check mostly keeps UniPC.
- For data that follow known equations, we recommend FMC. On the Lorenz system, FMC lowers the equation error of UniPC by 5%, whereas FMC<sup>+</sup> raises it by 7%.
- On the Air quality data of the TransFusion paper, the public sampler with active dropout has a better discriminative score (0.100) than FMC<sup>+</sup> (0.129).

## Reproduce the paper

All scores are in [`results/`](results), and one command rebuilds the tables from them.

```bash
python paper/tables.py
```

[docs/reproduce.md](docs/reproduce.md) covers the figures, the data sets, training, and the comparison with six other corrections.

| Folder | Content |
|---|---|
| [`fmc/`](fmc) | The method |
| [`examples/`](examples) | The quick start |
| [`benchmark/`](benchmark) | Data sets, model families, training and evaluation |
| [`results/`](results) | Scores of every model, with a [guide to the columns](results/README.md) |
| [`paper/`](paper) | Scripts for the tables and figures |

## Citation

```bibtex
@article{yin2026moresteps,
  title   = {More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models},
  author  = {Yin, Du and He, Estrid and Ba{\~n}uelos, Juli{\'a}n Jer{\'o}nimo and Yang, Yang and Hu, Feng and Luo, Yuchen and Tan, Yue and Xue, Hao and Sigg, Stephan and Salim, Flora},
  journal = {arXiv preprint arXiv:2612.50395},
  year    = {2026}
}
```

## License

The code is under the [MIT License](LICENSE). The benchmark downloads [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS), [PaD-TS](https://github.com/wmd3i/PaD-TS) and [TransFusion](https://github.com/fahim-sikder/TransFusion) from their authors, and these keep their own terms. Our solver follows [UniPC](https://github.com/wl-zhao/UniPC) and [DPM-Solver](https://github.com/LuChengTHU/dpm-solver), and the C-FID uses the encoder of [TS2Vec](https://github.com/zhihanyue/ts2vec). We thank the authors of all six projects.
