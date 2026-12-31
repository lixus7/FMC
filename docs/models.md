# Use FMC with a trained model

FMC works with any diffusion model for sequences that has a discrete noise schedule. It calls the network and never changes it.

```python
from fmc import FMC

sampler = FMC(network, alphas_cumprod, train, prediction="v", steps=20)
sampler.fit()
x = sampler.sample(4096)
```

## Public models

The snippets below assume that `model` is a trained model of the public code and that `train` is a tensor `(N, length, channels)` in `[-1, 1]`.

**Diffusion-TS** predicts the clean sequence.

```python
sampler = FMC(model.output, model.alphas_cumprod, train, prediction="x0")
```

**PaD-TS** predicts the clean sequence. Its schedule comes from the diffusion object of the training script.

```python
sampler = FMC(model, diffusion.alphas_cumprod, train, prediction="x0")
```

**TransFusion** puts the channels first and predicts v by default.

```python
network = lambda x, t: diffusion.model(x.transpose(1, 2), t, None).transpose(1, 2)
sampler = FMC(network, diffusion.alphas_cumprod, train, prediction="v")
```

[`benchmark/families.py`](../benchmark/families.py) holds complete wrappers for all six families of the paper.

## Self-check

The self-check needs validation data that the model has not seen and a function that turns sequences into feature vectors.

```python
report = sampler.self_check(val, features, n=16384)
print(report["mode"])    # "plain", "fmc" or "fmc+"
```

It draws samples with and without calibration from the same noise and compares both with the validation data by the Fréchet distance of the features. A calibrated sampler must be at least 5% closer, and it must be closer in at least 95% of 200 bootstrap replicates. If both FMC and FMC<sup>+</sup> pass, the closer one is kept. `modes=("fmc",)` leaves FMC<sup>+</sup> out.

The paper uses a TS2Vec encoder as `features`, so the distance is Context-FID. [`benchmark/cfid.py`](../benchmark/cfid.py) fits this encoder. `fmc.RandomConvFeatures(val)` is a light substitute without training.

## Options

| Argument | Meaning | Default |
|---|---|---|
| `prediction` | What the network returns, `"x0"`, `"eps"` or `"v"` with v = αε − σx₀ | `"x0"` |
| `steps` | Network evaluations per sample, `None` for all levels | `20` |
| `solver` | `"unipc"`, `"dpmpp"` for DPM-Solver++(2M), or `"ddim"` | `"unipc"` |
| `clamp` | Range of the data, applied to every clean prediction, or `None` | `(-1, 1)` |
| `clip` | Range of the gains | `(0.5, 2)` |
| `max_batch` | Largest number of sequences in one network call | depends on the length |

`fit(n=16384)` sets the size of the pilot batch. In the ablations of the paper, this size lowered the C-FID by 41%, compared with 23% for 1,024 sequences. A larger pilot batch added little.

`sample(mode=...)` overrides the self-check with `"plain"`, `"fmc"` or `"fmc+"`. `sample(noise=...)` starts from your own noise.

`state_dict()` and `load_state_dict()` save and restore the fitted maps.
