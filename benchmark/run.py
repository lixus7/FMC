"""Fit the C-FID encoder, run the self-check of a model, and score its samplers on test data.

    python benchmark/run.py prepare --data vdp48
    python benchmark/run.py check   --data vdp48 --family pad_ts --seed 5101 --config benchmark/configs/heldout.json
    python benchmark/run.py test    --data vdp48 --family pad_ts --seed 5101 --config benchmark/configs/heldout.json
    python benchmark/run.py collect --config benchmark/configs/heldout.json --out my_results

`check` never reads the test data. `test` runs every sampler of the config on each sampling seed, and `collect` writes
the CSV files that paper/tables.py reads, with the columns of results/.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import data
import families
import metrics
from cfid import Encoder, context_fid
from corrections import CORRECTIONS, banded_map
from fmc import FMC
from fmc.selfcheck import bootstrap


# ------------------------------------------------------------------------------------------------ samplers
class Samplers:
    """Turns the entries of a config into functions from noise to samples in [-1, 1], for one trained model."""

    def __init__(self, model, train, seed, config, device):
        self.model, self.train, self.seed, self.device = model, train, seed, device
        self.pilot, self.cache = config["pilot"], {}

    def solver(self, spec):
        return FMC(self.model, self.model.alphas_cumprod, self.train, prediction=self.model.prediction,
                   steps=spec["steps"], solver=spec["solver"], device=self.device)

    def __call__(self, spec, noise, seed=0):
        if spec["name"] == "ancestral":
            return ancestral(self.solver(dict(steps=None, solver="ddim")), noise, seed * 7 + 13)
        m = self.solver(spec)
        if "correction" in spec:
            options = dict(spec["correction"])
            key = json.dumps([spec["solver"], options], sort_keys=True)
            if key not in self.cache:
                self.cache[key] = CORRECTIONS[options.pop("method")](m, self.train, self.seed, **options)
            return self.cache[key].sample(noise)
        if "calibrate" not in spec:
            return m.sample(noise=noise, mode="plain")
        c = spec["calibrate"]
        fit = {k: c[k] for k in ("bands", "shared", "mean", "power") if k in c}
        places = tuple(c.get("places", ("pre", "post")))
        key = json.dumps([spec["solver"], spec["steps"], places, fit, c.get("pilot")], sort_keys=True)
        batch = c.get("pilot") == "batch"                         # fit on the generated batch itself
        if batch or key not in self.cache:
            options = dict(fit_map=banded_map(**fit)) if fit else {}
            m.fit(c.get("pilot", self.pilot["n"]) if not batch else None, self.seed * 1000 + self.pilot["seed"],
                  noise=noise if batch else None, places=places, **options)
            self.cache[key] = m
        return self.cache[key].sample(noise=noise, mode="fmc+" if c.get("final") else "fmc")


@torch.no_grad()
def ancestral(m, noise, seed):
    """The stochastic sampler of DDPM with all T levels."""
    g, x, a2 = torch.Generator(device=noise.device).manual_seed(seed), noise.clone(), m.schedule.alpha ** 2
    for t in m.levels:
        x0 = m.denoise(x, t)
        if t == 0:
            return x0
        before = a2[t - 1]
        beta = 1 - a2[t] / before
        x = float(beta * before.sqrt() / (1 - a2[t])) * x0 + float((1 - before) * (1 - beta).sqrt() / (1 - a2[t])) * x
        x = x + float((beta * (1 - before) / (1 - a2[t])).sqrt()) * torch.randn(x.shape, generator=g, device=x.device)


def to_data(x):
    return np.clip((x.cpu().numpy() + 1) * .5, 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ commands
def prepare(args):
    """The encoder of the C-FID and the real-data level: training subsets of the size of the test part against it."""
    train, val, test, spec = data.load(args.data_root, args.data, "train", "val", "test")
    path = Path(args.runs) / args.data / "encoder.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(spec["channels"], args.device).fit(val)
    encoder.save(path)
    real, size = encoder(test), min(len(test), len(train))
    subsets = [np.sort(np.random.default_rng(9500 + k).choice(len(train), size, replace=False)) for k in range(9)]
    level = float(np.mean([context_fid(real, encoder(train[i])) for i in subsets]))
    path.with_name("real_cfid.json").write_text(json.dumps(dict(real_cfid=level)) + "\n")
    print(f"{args.data}: encoder saved, C-FID of real data {level:.4f}")


def setup(args, *parts):
    config = json.loads(Path(args.config).read_text())
    train, *rest, spec = data.load(args.data_root, args.data, "train", *parts)
    encoder = Encoder(spec["channels"], args.device).load(Path(args.runs) / args.data / "encoder.pt")
    folder = Path(args.runs) / args.data / args.family / f"seed_{args.seed}"
    model = families.load(folder / "model.pt", args.device)
    samplers = Samplers(model, torch.from_numpy(train * 2 - 1).to(args.device), args.seed, config, args.device)
    return config, train, rest, spec, encoder, samplers, folder / Path(args.config).stem


def check(args):
    """Score every calibrated sampler and every correction against the validation data and the plain solver."""
    config, _, (val,), _, encoder, samplers, out = setup(args, "val")
    rule, entries = config["check"], {s["name"]: s for s in config["samplers"]}
    noise = noise_like(val, rule["n"], args.seed * 1000 + rule["seed"]).to(args.device)
    real = encoder(val)
    tensor = lambda f: torch.from_numpy(np.asarray(f)).to(args.device)
    plain, rows = {}, []

    def compare(name, base, resample=True):
        if base not in plain:
            f = encoder(to_data(samplers(entries[base], noise)))
            plain[base] = (f, context_fid(real, f))
        f = encoder(to_data(samplers(entries[name], noise)))
        d = context_fid(real, f)
        share = bootstrap(tensor(real), tensor(plain[base][0]), tensor(f), rule["replicates"], args.seed * 1000 + 505)
        rows.append(dict(sampler=name, cfid_unipc=plain[base][1], cfid=d, bootstrap_share=share))
        print(f"{name:45s} validation C-FID {d:.5f}  {base} {plain[base][1]:.5f}  closer in {share:.1%}", flush=True)

    for name, s in entries.items():
        if "calibrate" in s:
            compare(name, f"unipc_{s['steps']}")
    screen = {}
    for name, s in entries.items():                               # corrections: screen all, compare the best few
        if "correction" in s:
            try:
                d = context_fid(real, encoder(to_data(samplers(s, noise[:rule["screen"]]))))
                screen.setdefault(s["correction"]["method"], []).append((d, name))
            except (FloatingPointError, ValueError):
                pass
    for ranked in screen.values():
        for _, name in sorted(ranked)[:rule["top"]]:
            compare(name, "unipc_20")
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(rows, indent=1) + "\n")


def test(args):
    """Score every sampler of the config against the test data, on each sampling seed."""
    config, train, (real,), spec, encoder, samplers, out = setup(args, "test")
    features = encoder(real)
    out.mkdir(parents=True, exist_ok=True)
    for seed in config["sampling_seeds"][args.family]:
        noise, rows = noise_like(real, len(real), seed).to(args.device), []
        for s in config["samplers"]:
            start = time.time()
            x = samplers(s, noise, seed)
            seconds, x = time.time() - start, to_data(x)
            try:
                cfid = context_fid(features, encoder(x))
            except (FloatingPointError, ValueError):
                cfid = None
            row = dict(sampler=s["name"], nfe=s["steps"] or samplers.model.alphas_cumprod.numel(), cfid=cfid)
            row.update(metrics.statistics(x, real, train, spec))
            if s.get("learned_scores"):
                row.update(metrics.learned_scores(real, x, args.device))
            rows.append(row)
            print(f"seed {seed}  {s['name']:45s} C-FID {'unstable' if cfid is None else f'{cfid:.5f}'}  {seconds:6.1f} s", flush=True)
        (out / f"test_{seed}.json").write_text(json.dumps(rows, indent=1) + "\n")


def collect(args):
    """All finished runs of a config as CSV files with the columns of results/."""
    config, name = json.loads(Path(args.config).read_text()), Path(args.config).stem
    checks, runs = [], []
    for d in data.NAMES:
        for family, label in families.LABELS.items():
            for seed in config["model_seeds"][family]:
                folder = Path(args.runs) / d / family / f"seed_{seed}" / name
                key = dict(data_set=d, family=label, model_seed=seed)
                if (folder / "check.json").exists():
                    checks += [{**key, **r} for r in json.loads((folder / "check.json").read_text())]
                for f in sorted(folder.glob("test_*.json")):
                    runs += [{**key, "sampling_seed": int(f.stem[5:]), **r} for r in json.loads(f.read_text())]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for kind, rows in (("check", checks), ("runs", runs)):
        columns = list(dict.fromkeys(k for r in rows for k in r))
        with open(Path(args.out) / f"{name}_{kind}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, columns)
            w.writeheader()
            w.writerows(rows)
        print(f"{name}_{kind}.csv: {len(rows)} rows")


def noise_like(x, n, seed):
    return torch.randn(n, *x.shape[1:], generator=torch.Generator().manual_seed(seed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "check", "test", "collect"))
    ap.add_argument("--data")
    ap.add_argument("--family", choices=families.FAMILIES)
    ap.add_argument("--seed", type=int, help="training seed of the model")
    ap.add_argument("--config", default="benchmark/configs/heldout.json")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="my_results", help="folder for collect")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dict(prepare=prepare, check=check, test=test, collect=collect)[args.command](args)
