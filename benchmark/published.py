"""The data sets and metrics of the PaD-TS and TransFusion papers.

    python benchmark/published.py data --air AirQualityUCI.csv
    python benchmark/run.py prepare --data pad_stocks
    python benchmark/train.py --data pad_stocks --family pad_ts --seed 4101
    python benchmark/run.py check --data pad_stocks --family pad_ts --seed 4101 --config benchmark/configs/published.json
    python benchmark/published.py test --data pad_stocks --family pad_ts --seed 4101

`data` builds the eight sets with the loaders of the two public repositories. `test` runs the public sampler of the model
with all T steps and the four 20-NFE samplers, and scores them with the C-FID and with the metric files of the paper.
"""
import argparse
import json
import random
import sys

import numpy as np
import torch

import data
from cfid import context_fid
from families import PUBLIC, public
from run import noise_like, setup, to_data

EPOCHS = 5000                                                     # the default of the public TransFusion script
NAMES = ("pad_sines", "pad_mujoco", "pad_stocks", "pad_energy", "tf_sines", "tf_stocks", "tf_energy", "tf_air")


# ------------------------------------------------------------------------------------------------ data
def padts_sets(name):
    """Length 24. PaD-TS trains on every window of a series, so its two real sets have no held-out part. Two random
    halves of the windows serve for validation and test."""
    public("PaD-TS")
    if name == "pad_sines":
        from data_preprocessing.sine_dataloader import SineDataset
        make = lambda n, seed: SineDataset.sine_data_generation(no=n, seq_len=24, dim=5, save2npy=False, seed=seed)
        return dict(train=make(10000, 123), val=make(2048, 8101), test=make(4096, 8102)), dict(independent=True)
    if name == "pad_mujoco":                                      # needs dm_control
        from data_preprocessing.mujoco_dataloader import MuJoCoDataset
        x = MuJoCoDataset("mujoco", window=24, num=10000, dim=14, save2npy=False).rawdata
        order = np.random.default_rng(9022).permutation(len(x))
        parts = [x[np.sort(order[a:b])] for a, b in ((0, 7000), (7000, 8500), (8500, 10000))]
        lo, hi = parts[0].min((0, 1)), parts[0].max((0, 1))
        return dict(zip(("train", "val", "test"), ((p - lo) / (hi - lo) for p in parts))), dict(independent=True)
    from data_preprocessing.real_dataloader import CustomDataset
    kind = name[4:].rstrip("s")
    raw, scaler = CustomDataset.read_data(str(PUBLIC / "PaD-TS" / "dataset" / f"{kind}_data.csv"), kind)
    x = np.lib.stride_tricks.sliding_window_view(scaler.transform(raw), 24, axis=0).transpose(0, 2, 1)
    train, _ = CustomDataset.divide(x, 1.0, 123)
    order, half = np.random.default_rng(8201).permutation(len(x)), len(x) // 2
    extra = dict(independent=False, mmd_weight=0.0008 if kind == "stock" else 0.0005)
    return dict(train=train, val=x[np.sort(order[:half])], test=x[np.sort(order[half:])]), extra


def transfusion_sets(name, air):
    """Length 100, with the public random split of the windows into 80% training and 20% test data."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    public("TransFusion")
    import data_make
    split = lambda x: map(np.asarray, train_test_split(x, train_size=0.8, random_state=2021))
    if name == "tf_sines":
        def make(n, seed):
            np.random.seed(seed)
            return data_make.Sine_Pytorch(n, 100, 5).data
        train, _ = split(make(5000, 8301))
        parts, extra = dict(train=train, val=make(2048, 8302), test=make(4096, 8303)), dict(independent=True)
    else:
        if name == "tf_air":
            frame = pd.read_csv(air, delimiter=";", decimal=",").iloc[:-114, 2:15]
        else:
            frame = pd.read_csv(PUBLIC / "PaD-TS" / "dataset" / f"{name[3:].rstrip('s')}_data.csv")
        torch.manual_seed(8401)
        train, test = split(data_make.MakeDATA(frame, 100).samples)
        val = np.sort(np.random.default_rng(8402).choice(len(train), min(2048, len(train) // 2), replace=False))
        parts, extra = dict(train=train, val=train[val], test=test), dict(independent=False)
    return parts, dict(extra, updates=EPOCHS * -(-len(train) // 256))


# ------------------------------------------------------------------------------------------------ public samplers and metrics
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)


@torch.no_grad()
def public_sample(model, family, shape, n, seed, dropout=False, chunk=2048):
    """n sequences of the given shape in [0, 1] from the sampling function of the public code. dropout=True leaves the TransFusion network in
    training mode, as its public script does."""
    seed_all(seed)
    out, sizes = [], [min(chunk, n - k) for k in range(0, n, chunk)]
    if family == "pad_ts":
        from diffmodel_init import create_gaussian_diffusion
        diffusion = create_gaussian_diffusion(diffusion_steps=model.T, noise_schedule="cosine", loss="MSE",
                                              predict_xstart=True, rescale_timesteps=False)
        out = [(diffusion.p_sample_loop(model.net, (b, *shape), clip_denoised=True) + 1) / 2 for b in sizes]
    else:
        model.train(dropout)
        out = [model.diff.sample(batch_size=b).transpose(1, 2) for b in sizes]
        model.eval()
    return torch.cat(out).float().cpu().numpy()


def padts_metrics(real, fake, seed):
    """Value and functional dependency distribution shift, VDS and FDDS."""
    from eval_utils import MMD
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **k: self            # the public file calls .cuda()
    a, b = torch.tensor(real).float(), torch.tensor(fake).float()
    np.random.seed(seed % 2 ** 32)
    vds = float(MMD.VDS_Naive(a, b, "rbf").mean())
    a, b = (MMD.cross_correlation_distribution(z).unsqueeze(-1) for z in (a, b))
    return dict(vds=vds, fdds=float(MMD.BMMD_Naive(a, b, "rbf").mean()))


def transfusion_metrics(real, fake, seed, runs=3):
    """Long-sequence discriminative and predictive scores."""
    path = str(public("TransFusion"))
    sys.path.insert(0, path)                                      # its files import a module called utils
    import long_discriminative_score as disc
    import long_predictive_score as pred
    sys.path.remove(path)
    a, b, out = torch.tensor(real).float(), torch.tensor(fake).float(), dict(long_discriminative=[], long_predictive=[])
    for r in range(runs):
        seed_all(seed + r)
        out["long_discriminative"].append(float(disc.long_discriminative_score_metrics(a, b)))
        seed_all(seed + 500 + r)
        out["long_predictive"].append(float(pred.long_predictive_score_metrics(a, b)))
    return {k: float(np.mean(v)) for k, v in out.items()}


def test(args):
    config, train, (real,), spec, encoder, samplers, out = setup(args, "test")
    n = min(4096, len(real))
    if n < len(real):
        real = real[np.sort(np.random.default_rng(54321).choice(len(real), n, replace=False))]
    features, padts, model = encoder(real), args.family == "pad_ts", samplers.model
    out.mkdir(parents=True, exist_ok=True)
    for seed in config["sampling_seeds"][args.family]:
        noise, x = noise_like(real, n, seed).to(args.device), {}
        x["public"] = public_sample(model, args.family, train.shape[1:], n, seed * 7 + 13)
        if not padts:
            x["public, dropout active"] = public_sample(model, args.family, train.shape[1:], n, seed * 7 + 17, dropout=True)
        for s in config["samplers"]:
            x[s["name"]] = to_data(samplers(s, noise, seed))
        # PaD-TS scores against training sequences, TransFusion against its test part
        reference = train[np.sort(np.random.default_rng(seed).choice(len(train), n, replace=False))] if padts else real
        rows = []
        for name, z in x.items():
            paper = (padts_metrics if padts else transfusion_metrics)(reference, z, seed * 1000 + 11)
            rows.append(dict(sampler=name, cfid=context_fid(features, encoder(z)), **paper))
            print(f"seed {seed}  " + "  ".join(f"{k} {v:.5g}" if k != "sampler" else f"{v:24s}" for k, v in rows[-1].items()), flush=True)
        (out / f"paper_{seed}.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("data", "test"))
    ap.add_argument("names", nargs="*", help="data sets for `data`, default all")
    ap.add_argument("--air", help="AirQualityUCI.csv of the UCI repository, for tf_air")
    ap.add_argument("--data")
    ap.add_argument("--family", choices=("pad_ts", "transfusion_v"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--config", default="benchmark/configs/published.json")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.command == "test":
        test(args)
    else:
        for name in args.names or NAMES:
            parts, extra = padts_sets(name) if name.startswith("pad_") else transfusion_sets(name, args.air)
            data.save(name, args.data_root, parts, **extra)
