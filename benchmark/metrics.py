"""All measures of the paper except the C-FID. Arrays are (N, L, d) in [0, 1], and lower is better for every measure."""
import numpy as np
import torch
from torch import nn


def bands(length):
    """Four frequency bands: zero, and three bands split at one sixth and five twelfths of the Nyquist frequency."""
    k = length // 2
    a, b = max(1, round(k / 6)), max(2, round(5 * k / 12))
    return [(0, 0), (1, a), (a + 1, b), (b + 1, k)]


def band_power(x):
    """Power of the fluctuation around the mean profile in the four bands, summed over channels."""
    L = x.shape[1]
    w = np.full(L // 2 + 1, 2.0)
    w[0] = 1.0
    if L % 2 == 0:
        w[-1] = 1.0
    x = x.astype(np.float64)
    p = (np.abs(np.fft.rfft(x - x.mean(0), axis=1)) ** 2).mean(0).sum(-1) * w / L
    return np.array([p[a:b + 1].sum() for a, b in bands(L)])


def _total_power(x):
    return (np.abs(np.fft.rfft(x.astype(np.float64), axis=1)) ** 2).sum((0, 2)) / (x.shape[0] * x.shape[2])


def _autocorrelation(x, lags=5):
    v = x.astype(np.float64)
    v = (v - v.mean((0, 1))) / (v.std((0, 1)) + 1e-12)
    return np.stack([(v[:, k:] * v[:, :-k]).mean((0, 1)) for k in range(1, lags + 1)])


def _correlation(x):
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    flat = flat - flat.mean(0)
    cov = flat.T @ flat / (len(flat) - 1)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return cov / np.outer(sd, sd)


def structure(x, train, spec):
    """Residuals of the equations behind the synthetic data, and the share of exact zeros in Spikes-48."""
    s = spec.get("structure")
    if not s:
        return {}
    v = x.astype(np.float64)
    if s["kind"] == "zeros":
        zeros = [float((z[..., s["channel"]] <= 1e-6).mean()) for z in (x, train)]
        return dict(zero_fraction=zeros[0], zero_fraction_error=abs(zeros[0] - zeros[1]))
    if s["kind"] == "velocity":                                   # q[t + 1] - q[t] is a linear function of v[t + 1]
        out, tr = [], train.astype(np.float64)
        for q, u in ((0, 2), (1, 3)):
            step = tr[:, 1:, q] - tr[:, :-1, q]
            slope, shift = np.linalg.lstsq(np.stack([tr[:, 1:, u].ravel(), np.ones(step.size)], 1), step.ravel(), rcond=None)[0]
            r = (v[:, 1:, q] - v[:, :-1, q]) - (slope * v[:, 1:, u] + shift)
            out.append(np.sqrt((r ** 2).mean()) / step.std())
        return dict(equation_residual=float(np.mean(out)))
    raw = v * np.array(s["scale"]) + np.array(s["shift"])         # Lorenz: central differences against the equations
    a, b, c = raw[..., 0], raw[..., 1], raw[..., 2]
    f = np.stack([10 * (b - a), a * (28 - c) - b, a * b - 8 / 3 * c], -1)
    d = (raw[:, 2:] - raw[:, :-2]) / (2 * s["dt"])
    return dict(equation_residual=float(np.sqrt(((d - f[:, 1:-1]) ** 2).mean()) / np.sqrt((f ** 2).mean())))


def statistics(x, test, train, spec):
    """mean_shift and band_power_error compare with the training data, the others with the test data."""
    grid, top = np.linspace(0, 1, 2000), bands(x.shape[1])[-1][0]
    out = dict(
        mean_shift=float(np.sqrt(((x.mean(0) - train.mean(0)) ** 2).mean()) / np.sqrt(((train - train.mean(0)) ** 2).mean())),
        band_power_error=float(np.abs(np.log(band_power(x) / band_power(train))).mean()),
        high_frequency_power=float(abs(_total_power(test)[top:].sum() - _total_power(x)[top:].sum())),
        autocorrelation=float(np.abs(_autocorrelation(x) - _autocorrelation(test)).mean()),
        marginal_w1=float(np.mean([np.abs(np.quantile(x[..., c], grid) - np.quantile(test[..., c], grid)).mean()
                                   for c in range(x.shape[2])])))
    if x.shape[2] > 1:
        gap = np.abs(_correlation(test) - _correlation(x))
        out["cross_correlation"] = float(gap[np.tril_indices(x.shape[2])].sum() / 10)
    return {**out, **structure(x, train, spec)}


# ------------------------------------------------------------------------------------------------ learned scores
def _gru(inputs, hidden, device):
    gru, lin = nn.GRU(inputs, hidden, batch_first=True).to(device), nn.Linear(hidden, 1).to(device)
    for name, p in gru.named_parameters():
        nn.init.xavier_uniform_(p) if "weight" in name else nn.init.zeros_(p)
    with torch.no_grad():
        gru.bias_ih_l0[:2 * hidden].fill_(1.0)                    # the gates start as in TensorFlow
    nn.init.xavier_uniform_(lin.weight)
    nn.init.zeros_(lin.bias)
    return gru, lin, torch.optim.Adam([*gru.parameters(), *lin.parameters()], lr=1e-3)


def discriminative(real, fake, seed, device, hidden=None, updates=2000):
    """|0.5 - accuracy| of a GRU that tells real from generated sequences."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gru, lin, opt = _gru(real.shape[2], hidden or max(real.shape[2] // 2, 1), device)
    size = min(128, len(real), len(fake))
    split = []
    for x in (real, fake):
        order, k = rng.permutation(len(x)), int(len(x) * 0.8)
        x = torch.as_tensor(x, device=device)
        split.append((x[order[:k]], x[order[k:]]))
    (train_real, test_real), (train_fake, test_fake) = split

    def score(x):
        return lin(gru(x)[1][-1]).squeeze(-1)
    bce = nn.functional.binary_cross_entropy_with_logits
    for _ in range(updates):
        i, j = (torch.as_tensor(rng.integers(0, len(x), size=size), device=device) for x in (train_real, train_fake))
        a, b = score(train_real[i]), score(train_fake[j])
        loss = bce(a, torch.ones_like(a)) + bce(b, torch.zeros_like(b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = (score(test_real) > 0).sum() + (score(test_fake) <= 0).sum()
    return abs(0.5 - float(right) / (len(test_real) + len(test_fake)))


def predictive(real, fake, seed, device, updates=5000):
    """Error on real data of a one-step forecaster trained on generated data."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d = real.shape[2]
    gru, lin, opt = _gru(max(d - 1, 1), max(d // 2, 1), device)

    def pairs(x):
        x = torch.as_tensor(x, device=device)
        return x[:, :-1, :-1] if d > 1 else x[:, :-1], x[:, 1:, -1:]
    (x, y), (x_real, y_real) = pairs(fake), pairs(real)
    for _ in range(updates):
        i = torch.as_tensor(rng.integers(0, len(x), size=min(128, len(x))), device=device)
        loss = (torch.sigmoid(lin(gru(x[i])[0])) - y[i]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((torch.sigmoid(lin(gru(x_real)[0])) - y_real).abs().mean())


def learned_scores(real, fake, device, seeds=(7101, 7102, 7103)):
    """Means over three runs. The large discriminative score uses 32 hidden units, because the standard classifier has
    one or two units on data sets with few channels."""
    mean = lambda f, **k: float(np.mean([f(real, fake, s, device, **k) for s in seeds]))
    return dict(discriminative=mean(discriminative), discriminative_large=mean(discriminative, hidden=32),
                predictive=mean(predictive))
