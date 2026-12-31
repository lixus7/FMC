"""Train one model of the benchmark with the recipe of its family.

    python benchmark/train.py --data vdp48 --family pad_ts --seed 5101

Writes <runs>/<data>/<family>/seed_<seed>/model.pt. A run that hits a non-finite loss stops with exit code 7, and the
next seed of the list in configs/seeds.json takes its place.
"""
import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")         # repeatable matrix products on a GPU
import torch

import data
import families


def updates_for(family, length, channels, data_set):
    """Number of updates of a full training run."""
    if family == "diffusion_ts":
        return 12000 if length <= 24 else 15000 if length <= 64 else 20000
    if family == "pad_ts":
        return 100000 if channels >= 10 else 70000
    if family.startswith("transfusion"):
        return 80000
    base = 20000 if length <= 48 else 30000
    return 4 * base if family == "ddpm" and data_set in ("lorenz192", "vdp192", "insect256") else base


class Stop(Exception):
    pass


def check(value):
    if not bool(torch.isfinite(value)):
        raise Stop
    return float(value.detach())


def train_diffusion_ts(model, x, updates, log):
    """The loop of the public code: Adam, warm-up and reduction on a plateau, EMA 0.995, two half batches of 128."""
    from ema_pytorch import EMA
    from engine.lr_sch import ReduceLROnPlateauWithWarmup
    dev = next(model.parameters()).device
    opt = torch.optim.Adam(model.net.parameters(), lr=1e-5, betas=(.9, .96))
    schedule = ReduceLROnPlateauWithWarmup(optimizer=opt, factor=0.5, min_lr=1e-5, patience=3000, threshold=0.1,
                                           threshold_mode="rel", verbose=False, warmup=500, warmup_lr=0.0008)
    ema = EMA(model.net, beta=.995, update_every=10).to(dev)
    for step in range(updates):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(2):
            loss = model.loss(x[torch.randint(len(x), (128,))].to(dev)) / 2
            total += check(loss)
            loss.backward()
        check(torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.))
        opt.step()
        schedule.step(total)
        ema.update()
        log(step, total)
    model.net.load_state_dict(ema.ema_model.state_dict())


def train_own(model, x, updates, log):
    """DDPM and Conv: AdamW at 3e-4 with 500 warm-up updates and cosine decay to 3e-5, batch 256, EMA 0.999."""
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    ema = copy.deepcopy(model).requires_grad_(False)
    for step in range(updates):
        progress = (step - 500) / max(updates - 500, 1)
        lr = 3e-4 * (step + 1) / 500 if step < 500 else 3e-5 + 2.7e-4 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = model.loss(x[torch.randint(len(x), (256,))].to(dev))
        value = check(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters()):
                a.mul_(decay).add_(b, alpha=1 - decay)
        log(step, value)
    model.load_state_dict(ema.state_dict())


def train_pad_ts(model, x, updates, log, mmd_weight=0.0005):
    """The loop of the public code: AdamW at 1e-4 with linear decay, batch 64 at one shared diffusion level, squared error
    on x0 plus the population-level MMD term. With one channel that term is undefined, so the squared error is used
    alone, an option of the public code."""
    from diffmodel_init import create_gaussian_diffusion
    from resample import Batch_Same_Sampler
    dev = next(model.parameters()).device
    diffusion = create_gaussian_diffusion(diffusion_steps=model.T, noise_schedule="cosine", predict_xstart=True,
                                          loss="MSE_MMD" if x.shape[2] > 1 else "MSE", rescale_timesteps=False)
    levels = Batch_Same_Sampler(diffusion)
    opt = torch.optim.AdamW(model.net.parameters(), lr=1e-4, weight_decay=0.0)
    for step in range(updates):
        opt.zero_grad()
        batch = x[torch.randperm(len(x))[:64]].to(dev)
        t, weights = levels.sample(64, dev)
        terms = diffusion.training_losses(model.net, batch, t)
        loss = (terms["mse"] * weights).mean()
        if "mmd" in terms:
            loss = loss + mmd_weight * terms["mmd"]
        value = check(loss)
        loss.backward()
        for group in opt.param_groups:
            group["lr"] = 1e-4 * (1 - step / updates)
        opt.step()
        log(step, value)


def train_transfusion(model, x, updates, log):
    """The loop of the public code: Adam at 1e-4, batch 256 in one fixed random order."""
    dev = next(model.parameters()).device
    x = x.transpose(1, 2).contiguous()                            # in [0, 1], the public loss scales it to [-1, 1]
    order, step = torch.randperm(len(x)), 0
    opt = torch.optim.Adam(model.diff.parameters(), lr=1e-4, betas=(0.9, 0.99))
    while step < updates:
        for i in range(0, len(x), 256):
            if step == updates:
                break
            opt.zero_grad()
            loss = model.diff(x[order[i:i + 256]].to(dev))
            value = check(loss)
            loss.backward()
            opt.step()
            log(step, value)
            step += 1


def train(family, x, seed, updates, device, **options):
    """x: training data in [0, 1] as a numpy array."""
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.use_deterministic_algorithms(family == "diffusion_ts")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = families.build(family, *x.shape[1:]).to(device).train()
    start, recent = time.time(), []

    def log(step, loss):
        recent.append(loss)
        if (step + 1) % 2000 == 0 or step + 1 in (100, updates):
            print(f"{step + 1:7d} updates  loss {np.mean(recent[-100:]):.5f}  {time.time() - start:6.0f} s", flush=True)

    if family.startswith("transfusion"):
        train_transfusion(model, torch.from_numpy(x), updates, log)
    else:
        loop = {"diffusion_ts": train_diffusion_ts, "pad_ts": train_pad_ts, "ddpm": train_own, "conv": train_own}[family]
        loop(model, torch.from_numpy(x * 2 - 1), updates, log, **options)
    return model.eval()


def save(model, path, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, **info), path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--family", required=True, choices=families.FAMILIES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--updates", type=int, help="shorter runs for a test")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    x, spec = data.load(args.data_root, args.data, "train")
    L, d = spec["length"], spec["channels"]
    updates = args.updates or spec.get("updates") or updates_for(args.family, L, d, args.data)
    options = {"mmd_weight": spec["mmd_weight"]} if "mmd_weight" in spec else {}
    out = Path(args.runs) / args.data / args.family / f"seed_{args.seed}" / "model.pt"
    print(f"{args.data} {args.family} seed {args.seed}: {len(x)} sequences, {updates} updates on {args.device}", flush=True)
    try:
        model = train(args.family, x, args.seed, updates, args.device, **options)
    except Stop:
        sys.exit(7)
    save(model, out, family=args.family, length=L, channels=d, data=args.data, seed=args.seed, updates=updates)
    print("saved", out)
