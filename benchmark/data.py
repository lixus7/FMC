"""Build the eleven data sets of the benchmark. Every sequence is an independent draw or an independent recording.

    python benchmark/data.py                    all data sets, into data/
    python benchmark/data.py vdp48 lorenz64     only these
    python benchmark/data.py --out /big/disk    somewhere else

Each data set becomes data/<name>/{train,val,test}.npy, float32 arrays (N, L, d) in [0, 1], and spec.json. The seven
synthetic sets need numpy only. The four real ones are downloaded from the UCR and UEA archive by sktime.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SIZES = dict(train=10000, val=2048, test=4096)


# ------------------------------------------------------------------------------------------------ synthetic data
def gaussian_process(n, rng, length=24, d=4):
    """Stationary Gaussian process with a banded spectrum, channel correlations that differ between low and high
    frequencies, and a smooth mean profile."""
    k = np.arange(length // 2 + 1)
    spectrum = np.where(k == 0, 1.0, np.where(k <= 2, 0.6, np.where(k <= 5, 0.2, 0.05)))
    w = np.full(len(k), 2.0)
    w[0] = 1.0
    if length % 2 == 0:
        w[-1] = 1.0
    v = spectrum * w / (spectrum * w).sum()
    z = (rng.standard_normal((n, len(k), d)) + 1j * rng.standard_normal((n, len(k), d))) / np.sqrt(2)
    scale = np.sqrt(v) * length / np.sqrt(2)
    z[:, 0] = rng.standard_normal((n, d))
    scale[0] = np.sqrt(v[0]) * length
    if length % 2 == 0:
        z[:, -1] = rng.standard_normal((n, d))
        scale[-1] = np.sqrt(v[-1]) * length
    z = z * scale[None, :, None]
    low = np.array([[1, .6, .2, 0], [0, .8, .5, .1], [0, 0, .9, .4], [0, 0, 0, 1.]])
    high = np.array([[1, -.4, 0, 0], [0, 1, -.4, 0], [0, 0, 1, -.4], [0, 0, 0, 1.]])
    low, high = (m / np.linalg.norm(m, axis=1, keepdims=True) for m in (low, high))
    x = np.fft.irfft(np.where((k <= 2)[None, :, None], z @ low.T, z @ high.T), n=length, axis=1)
    t = np.arange(length)[None, :, None] / length
    mean = 0.25 * np.sin(2 * np.pi * (t + np.arange(d)[None, None, :] / d))
    return np.clip(0.5 + 0.11 * (x + mean), 0, 1)


def sines(n, rng, length=96, d=5):
    """Sinusoids with random frequency and phase."""
    f, phase = rng.uniform(0, .1, (n, 1, d)), rng.uniform(0, .1, (n, 1, d))
    return (np.sin(f * np.arange(length)[None, :, None] + phase) + 1) * .5


def van_der_pol(n, rng, length=48, dt=0.08):
    """Two independent Van der Pol oscillators, channels (q1, q2, v1, v2). The semi-implicit Euler rule makes
    q[t + 1] - q[t] = dt * v[t + 1] exact."""
    out = np.zeros((n, length, 4))
    for j in range(2):
        mu = rng.uniform(0.5, 2.5, n)
        q, v = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n)
        start = rng.integers(200, 600, n)
        for step in range(600 + length):
            v = v + dt * (mu * (1 - q * q) * v - q)
            q = q + dt * v
            i = step - start
            ok = (i >= 0) & (i < length)
            out[ok, i[ok], j], out[ok, i[ok], 2 + j] = q[ok], v[ok]
    out[..., :2] = (out[..., :2] + 3.0) / 6.0
    out[..., 2:] = (out[..., 2:] + 6.5) / 13.0
    return out


def lorenz(n, rng, length=64, dt=0.02):
    """Pieces of the Lorenz attractor (sigma 10, rho 28, beta 8/3), integrated with fourth-order Runge-Kutta."""
    def f(s):
        x, y, z = s[:, 0], s[:, 1], s[:, 2]
        return np.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z], 1)
    s = rng.normal(0, 1, (n, 3)) + np.array([1., 1., 25.])
    start = rng.integers(500, 1500, n)
    out = np.zeros((n, length, 3))
    for step in range(1500 + length):
        k1 = f(s)
        k2 = f(s + dt / 2 * k1)
        k3 = f(s + dt / 2 * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        i = step - start
        ok = (i >= 0) & (i < length)
        out[ok, i[ok]] = s[ok]
    out[..., 0] = (out[..., 0] + 24) / 48
    out[..., 1] = (out[..., 1] + 32) / 64
    out[..., 2] = out[..., 2] / 56
    return out


def spikes(n, rng, length=48):
    """An autoregressive signal g seen through three channels: its level, max(0, g - 0.8), which is exactly zero most of
    the time, and a saturating function with noise."""
    rho, g = 0.9, np.zeros((n, length))
    g[:, 0] = rng.standard_normal(n)
    for t in range(1, length):
        g[:, t] = rho * g[:, t - 1] + np.sqrt(1 - rho * rho) * rng.standard_normal(n)
    level = np.clip(0.5 + 0.14 * g, 0, 1)
    sparse = np.clip(0.35 * np.maximum(0, g - 0.8), 0, 1)
    bounded = np.clip(0.5 + 0.25 * np.tanh(g) + 0.03 * rng.standard_normal((n, length)), 0, 1)
    return np.stack([level, sparse, bounded], -1)


SYNTHETIC = {                                                     # name: (generator, seed of the training part)
    "gp24": (gaussian_process, 9601), "sines96": (sines, 9611), "vdp48": (van_der_pol, 9621),
    "vdp192": (lambda n, rng: van_der_pol(n, rng, length=192), 9661), "lorenz64": (lorenz, 9631),
    "lorenz192": (lambda n, rng: lorenz(n, rng, length=192), 9651), "spikes48": (spikes, 9641)}
ARCHIVE = {                                                       # pooled, split at random by instance, cropped in time
    "tiselac23": dict(sets=["Tiselac"], crop=None, train=30000, val=2048, test=4096),
    "crop46": dict(sets=["Crop"], crop=None, train=17000, val=2048, test=4096),
    "insect256": dict(sets=["InsectSound"], crop=(172, 428), train=30000, val=2048, test=4096),
    "ford256": dict(sets=["FordA", "FordB"], crop=(0, 256), train=6295, val=1024, test=2048)}
NAMES = (*SYNTHETIC, *ARCHIVE)
LABELS = {"gp24": "GP-24", "sines96": "Sines-96", "vdp48": "VdP-48", "vdp192": "VdP-192", "lorenz64": "Lorenz-64",
          "lorenz192": "Lorenz-192", "spikes48": "Spikes-48", "tiselac23": "Tiselac-23", "crop46": "Crop-46",
          "insect256": "Insect-256", "ford256": "Ford-256"}
_LORENZ = dict(kind="lorenz", dt=0.02, scale=[48, 64, 56], shift=[-24, -32, 0])
STRUCTURE = {"vdp48": dict(kind="velocity"), "vdp192": dict(kind="velocity"), "lorenz64": _LORENZ, "lorenz192": _LORENZ,
             "spikes48": dict(kind="zeros", channel=1)}


def from_archive(conf, cache):
    from sktime.datasets import load_UCR_UEA_dataset
    parts = [load_UCR_UEA_dataset(name, split=None, return_X_y=True, return_type="numpy3D", extract_path=cache)[0]
             for name in conf["sets"]]
    x = np.concatenate([np.transpose(p, (0, 2, 1)).astype(np.float64) for p in parts])
    x = x[:, slice(*conf["crop"])] if conf["crop"] else x
    order, out, start = np.random.default_rng(9701).permutation(len(x)), {}, 0
    for part in ("train", "val", "test"):
        out[part] = x[order[start:start + conf[part]]]
        start += conf[part]
    lo, hi = (np.percentile(out["train"], q, axis=(0, 1)) for q in (0.1, 99.9))
    return {part: np.clip((v - lo) / (hi - lo), 0, 1) for part, v in out.items()}


def build(name, root, cache=None):
    if name in SYNTHETIC:
        make, seed = SYNTHETIC[name]
        parts = {p: make(SIZES[p], np.random.default_rng(seed + i)) for i, p in enumerate(("train", "val", "test"))}
    else:
        parts = from_archive(ARCHIVE[name], cache)
    save(name, root, parts, structure=STRUCTURE.get(name))


def save(name, root, parts, **extra):
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    for part, x in parts.items():
        np.save(out / f"{part}.npy", np.ascontiguousarray(x, dtype=np.float32))
    _, length, channels = parts["train"].shape
    spec = dict(name=name, length=length, channels=channels, sizes={p: len(x) for p, x in parts.items()}, **extra)
    (out / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"{name:10s} length {length:3d}  channels {channels:2d}  {spec['sizes']}", flush=True)


def load(root, name, *parts):
    """The requested arrays, followed by the spec."""
    d = Path(root) / name
    return (*[np.load(d / f"{p}.npy") for p in parts], json.loads((d / "spec.json").read_text()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {', '.join(NAMES)}")
    ap.add_argument("--out", default="data")
    ap.add_argument("--cache", default=None, help="folder for the archive downloads of sktime")
    args = ap.parse_args()
    for name in args.names or NAMES:
        build(name, args.out, args.cache)
