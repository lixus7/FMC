"""FMC on a small diffusion model, in a few minutes on a CPU.

    python examples/quickstart.py

The script trains a small network on synthetic sequences with a short oscillation at a random time. The network could be
any trained diffusion model. FMC then calibrates the 20-step UniPC solver of this network, and the table compares the
samples with the full-length sampler.
"""
import math
import time

import torch

from fmc import FMC, RandomConvFeatures, frechet_distance, mean_shift, power_ratio, spectral_error

L, T = 64, 500


def sequences(n, seed):
    """An oscillation with random time, frequency, phase and strength on a slow wave, with a little noise."""
    g = torch.Generator().manual_seed(seed)
    u = lambda low, high: low + (high - low) * torch.rand(n, 1, generator=g)
    t = torch.arange(L) / L
    burst = torch.exp(-((t - u(.25, .75)) / .15) ** 2) * torch.sin(2 * math.pi * (u(6, 14) * t + u(0, 1)))
    x = u(.4, .9) * burst + .25 * torch.sin(2 * math.pi * t) + .05 * torch.randn(n, L, generator=g)
    return x.clamp(-1, 1)[..., None]


class Network(torch.nn.Module):
    """A residual MLP that predicts v = alpha eps - sigma x0."""

    def __init__(self, width=256):
        super().__init__()
        self.inp, self.out = torch.nn.Linear(L, width), torch.nn.Linear(width, L)
        self.time = torch.nn.Sequential(torch.nn.Linear(32, width), torch.nn.SiLU(), torch.nn.Linear(width, width))
        self.blocks = torch.nn.ModuleList([torch.nn.Sequential(
            torch.nn.LayerNorm(width), torch.nn.Linear(width, 2 * width), torch.nn.GELU(),
            torch.nn.Linear(2 * width, width)) for _ in range(3)])

    def forward(self, x, t):
        angle = t[:, None] * torch.exp(-math.log(1e4) * torch.arange(16) / 16)
        e, h = self.time(torch.cat([angle.sin(), angle.cos()], 1)), self.inp(x.flatten(1))
        for block in self.blocks:
            h = h + block(h + e)
        return self.out(h).view_as(x)


def cosine_schedule():
    u = torch.linspace(0, 1, T + 1, dtype=torch.float64)
    f = torch.cos((u + .008) / 1.008 * math.pi / 2) ** 2
    return torch.cumprod(1 - (1 - f[1:] / f[:-1]).clamp(0, .999), 0)


def train_network(x, alphas_cumprod, updates=3000):
    net, alpha, sigma = Network(), alphas_cumprod.sqrt().float(), (1 - alphas_cumprod).sqrt().float()
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    for step in range(updates):
        x0, t = x[torch.randint(len(x), (256,))], torch.randint(T, (256,))
        eps, a, s = torch.randn_like(x0), alpha[t][:, None, None], sigma[t][:, None, None]
        loss = (net(a * x0 + s * eps, t) - (a * eps - s * x0)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
        if (step + 1) % 1000 == 0:
            print(f"  update {step + 1}, loss {loss.item():.4f}", flush=True)
    return net.eval()


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))        # these small matrices gain nothing from more threads
    torch.manual_seed(0)
    train, val, test = sequences(8000, 1), sequences(2048, 2), sequences(4096, 3)
    alphas_cumprod = cosine_schedule()
    print("1. Train a small network")
    net = train_network(train, alphas_cumprod)

    print("2. Fit FMC and run the self-check")
    start = time.time()
    fmc = FMC(net, alphas_cumprod, train, prediction="v", steps=20).fit(n=8192)
    features = RandomConvFeatures(val)
    report = fmc.self_check(val, features, n=4096)
    print(f"  the self-check chose {report['mode']} ({time.time() - start:.0f} s)")

    print("3. Sample")
    full = FMC(net, alphas_cumprod, train, prediction="v", steps=None, solver="ddim")
    samples = {
        "Full-length DDIM": (T, full.sample(4096, seed=5)),
        "UniPC": (20, fmc.sample(4096, seed=5, mode="plain")),
        "UniPC + FMC": (20, fmc.sample(4096, seed=5, mode="fmc")),
        "UniPC + FMC+": (20, fmc.sample(4096, seed=5, mode="fmc+")),
        "Real data": ("", train[:4096])}
    print(f"\n{'':18s}{'NFE':>5s}{'Distance':>10s}{'Power':>8s}{'Spectral error':>16s}{'Mean shift':>12s}")
    for name, (nfe, x) in samples.items():
        d = frechet_distance(features(test), features(x))
        print(f"{name:18s}{nfe:>5}{d:10.2f}{power_ratio(x, train):8.2f}{spectral_error(x, train):16.3f}{mean_shift(x, train):12.3f}")
    print("\nDistance is the Frechet distance to test data in a random feature space, lower is better. Power is the total"
          "\npower relative to the training data, 1 is right.")


if __name__ == "__main__":
    main()
