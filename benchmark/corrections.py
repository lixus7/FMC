"""Six training-free corrections from image diffusion, ported to sequences, and the variants of FMC in the ablations.

Each correction wraps an uncalibrated sampler `m` (an fmc.FMC object) and samples on its solver and time grid.
"""
import math

import torch

from fmc import AffineMap, full_grid, solve


class Correction:
    """Base class: the plain solver. Subclasses change the clean prediction or the state after a solver step."""

    def __init__(self, m, train, seed):
        self.m, self.seed, self.steps = m, seed, len(m.levels)

    def denoise(self, x, t):
        return self.m.denoise(x, t)

    def on_state(self, place, t, x):
        return self.after_step(t, x) if place == "pre" else x

    def after_step(self, t, x):
        """The state after a solver step into level t. The returned sample counts as level -1."""
        return x

    def sample(self, noise):
        self.count = 0
        x = solve(self.denoise, self.m.schedule, noise, self.m.levels, self.m.solver, self.on_state)
        return self.after_step(-1, x).clamp(-1.0, 1.0)


class EpsilonScaling(Correction):
    """Ning et al., ICLR 2024: divide the predicted noise by a factor at every step."""

    def __init__(self, m, train, seed, factor=1.0, slope=0.0, skip_first=False):
        super().__init__(m, train, seed)
        self.factor, self.slope, self.skip = factor, slope, int(skip_first)

    def denoise(self, x, t):
        x0 = self.m.predict(x, t)
        if self.count >= self.skip:
            alpha, sigma = self.m.schedule(t)
            factor = self.factor + self.slope * (self.steps - 1 - self.count)
            x0 = (x - sigma * ((x - alpha * x0) / sigma) / factor) / alpha
        self.count += 1
        return x0.clamp(-1.0, 1.0)


class TimeShift(Correction):
    """Li et al., ICLR 2024: search a window of levels for the one whose variance matches the current state.

    form "input" shows the network the matching level. form "output" is the DDIM variant of the public code, which steps
    to the level that matches. target "noise" compares with 1 - alpha^2, "marginal" adds the variance of the data.
    """

    def __init__(self, m, train, seed, window, cutoff, form="input", target="noise"):
        super().__init__(m, train, seed)
        T = m.schedule.T
        self.window, self.cutoff, self.form = max(1, round(window * T)), max(0, round(cutoff * T)), form
        a2 = (m.schedule.alpha ** 2).float()
        data = float(train.flatten(1).var(1).mean()) if target == "marginal" else 0.0
        self.variance = a2 * data + (1 - a2)

    def match(self, x, t, half):
        levels = (t + torch.arange(-half, half + 1, device=x.device)).clamp(0, len(self.variance) - 1)
        gap = (self.variance[levels][None] - x.flatten(1).var(1)[:, None]) ** 2
        return levels[gap.argmin(1)]

    def denoise(self, x, t):
        if self.form == "output" or t <= self.cutoff:
            return self.m.denoise(x, t)
        return self.m.predict(x, t, network_t=self.match(x, t, self.window)).clamp(-1.0, 1.0)

    def sample(self, noise):
        if self.form == "input":
            return super().sample(noise)
        x, sch = noise, self.m.schedule
        for i, t in enumerate(self.m.levels):
            x0 = self.m.denoise(x, t)
            if t == 0:
                return x0
            s, (alpha, sigma) = self.m.levels[i + 1], sch(t)
            if i and s > self.cutoff:
                s = self.match(x, s, self.window // 2)
            shape = (-1, 1, 1)
            x = sch.alpha[s].float().view(shape) * x0 + sch.sigma[s].float().view(shape) * ((x - alpha * x0) / sigma)


class ManifoldConstraint(Correction):
    """Yao et al., ICLR 2025: rescale each clean prediction to the average variance of 64 full-length chains."""

    def __init__(self, m, train, seed, start):
        super().__init__(m, train, seed)
        self.start, self.target = max(0, round(start * m.schedule.T)), {}

        def record(x, t):
            x0 = m.denoise(x, t)
            self.target[t] = x0.flatten(1).var(1, unbiased=False).mean()
            return x0
        solve(record, m.schedule, m.noise(64, seed * 1000 + 64), full_grid(m.schedule.T), "ddim")

    def denoise(self, x, t):
        x0 = self.m.denoise(x, t)
        if t < self.start:
            return x0
        mean = x0.mean((1, 2), keepdim=True)
        var = x0.flatten(1).var(1, unbiased=False).clamp_min(1e-12).view(-1, 1, 1)
        return ((self.target[t] / var).sqrt() * (x0 - mean) + mean).clamp(-1.0, 1.0)


class FrequencyRegulation(Correction):
    """Yu and Zhan, ACM MM 2025: reweight the two bands of a one-level Haar transform after every step. The high band is
    reweighted in the last fifth of the steps."""

    def __init__(self, m, train, seed, low, high):
        super().__init__(m, train, seed)
        self.low, self.high, self.first_high = low, high, self.steps - math.ceil(0.2 * self.steps) + 1

    def after_step(self, t, x):
        self.count += 1
        sigma = float(self.m.schedule.sigma[t]) if t >= 0 else 0.0
        low, high = 1.0 + self.low * sigma, self.high if self.count >= self.first_high else 1.0
        L = x.shape[1]
        y = torch.nn.functional.pad(x, (0, 0, 0, L % 2))
        a = (y[:, 0::2] + y[:, 1::2]) * (low / math.sqrt(2.0))
        b = (y[:, 0::2] - y[:, 1::2]) * (high / math.sqrt(2.0))
        return torch.stack([(a + b) / math.sqrt(2.0), (a - b) / math.sqrt(2.0)], 2).reshape(y.shape)[:, :L]


class SpectralCorrection(Correction):
    """Kim and Kim, 2026: move the band powers of every sample part of the way to a target after each step. The power law
    of natural images is replaced by the exact target of the forward process."""

    def __init__(self, m, train, seed, strength, bands, levels="all"):
        super().__init__(m, train, seed)
        self.strength, self.levels = strength, levels
        L = train.shape[1]
        self.index = band_index(L, bands).to(m.device)
        self.weight = band_weights(L, self.index)                 # (bands, frequencies)
        f = torch.fft.rfft(train.to(m.device).double(), dim=1)
        self.power, self.white = self.weight @ (f.real ** 2 + f.imag ** 2).mean(0), self.weight.sum(1) * L

    def after_step(self, t, x):
        self.count += 1
        if self.levels == "first half" and self.count > self.steps // 2:
            return x
        alpha, sigma = (self.m.schedule.alpha[t], self.m.schedule.sigma[t]) if t >= 0 else (1.0, 0.0)
        target = alpha ** 2 * self.power + sigma ** 2 * self.white[:, None]
        f = torch.fft.rfft(x.double(), dim=1)
        power = torch.einsum("bf,nfd->nbd", self.weight, f.real ** 2 + f.imag ** 2)
        gain = ((target[None] + 1e-8) / (power + 1e-8)) ** (self.strength / 2)
        gain[:, self.index[0]] = 1.0                              # the zero frequency is left alone
        return torch.fft.irfft(f * gain[:, self.index], n=x.shape[1], dim=1).float()


class SpectralAlignment(Correction):
    """Kobayashi et al., 2026: step along the gradient of a log-spectral loss after each solver step. The reference is the
    mean spectrum of the clean prediction on noised training data at the same level. wrt "x0" drops the factor
    1 / alpha of the gradient, which is very large at the first level of a cosine schedule."""

    def __init__(self, m, train, seed, step_size, asymmetry, wrt="state", n=4096):
        super().__init__(m, train, seed)
        self.step_size, self.asymmetry, self.wrt, self.reference = step_size, asymmetry, wrt, {}
        g = torch.Generator().manual_seed(seed * 1000 + 77)
        x0 = train[torch.randperm(len(train), generator=g)[:n]].to(m.device).float()
        for t in m.levels:
            alpha, sigma = m.schedule(t)
            xt = alpha * x0 + sigma * torch.randn(x0.shape, generator=g).to(m.device)
            self.reference[t] = self.spectrum(m.denoise(xt, t)).mean(0).clamp_min(1e-12)

    @staticmethod
    def spectrum(x):
        f = torch.fft.rfft(x.double(), dim=1)[:, 1:]
        return f.real ** 2 + f.imag ** 2

    def denoise(self, x, t):
        x0 = self.m.denoise(x, t)
        with torch.enable_grad():
            z = x0.detach().double().requires_grad_(True)
            d = torch.log10(self.spectrum(z) + 1e-8) - torch.log10(self.reference[t])
            loss = (torch.relu(d) + self.asymmetry * torch.relu(-d)).pow(2).sum(1).clamp_min(1e-24).sqrt().sum()
            grad, = torch.autograd.grad(loss, z)
        self.grad = (grad / float(self.m.schedule.alpha[t]) if self.wrt == "state" else grad).float()
        return x0

    def after_step(self, t, x):
        return x - self.step_size * self.grad


CORRECTIONS = {"epsilon_scaling": EpsilonScaling, "time_shift": TimeShift, "manifold_constraint": ManifoldConstraint,
               "frequency_regulation": FrequencyRegulation, "spectral_correction": SpectralCorrection,
               "spectral_alignment": SpectralAlignment}


# ------------------------------------------------------------------------------------------------ frequency bands
def band_index(L, bands):
    """The band of each of the L // 2 + 1 frequencies. bands: 1, 2, 4, 8 or "all" for one band per frequency."""
    k = L // 2
    if bands == "all":
        return torch.arange(k + 1)
    if bands == 1:
        return torch.zeros(k + 1, dtype=torch.long)
    if bands == 2:
        last = [k]
    elif bands == 4:
        last = [max(1, round(k / 6)), max(2, round(5 * k / 12)), k]
    else:
        groups = min(bands - 1, k)                                # the zero frequency and groups of nearly equal size
        last = [int(g[-1]) for g in torch.arange(1, k + 1).tensor_split(groups)]
    index = torch.zeros(k + 1, dtype=torch.long)
    for i, (a, b) in enumerate(zip([0] + last, last)):
        index[a + 1:b + 1] = i + 1
    return index


def band_weights(L, index):
    """Matrix (bands, frequencies) that sums |F_k|^2 to the power of each band in the time domain."""
    w = torch.full((L // 2 + 1,), 2.0 / L, dtype=torch.float64, device=index.device)
    w[0] = 1.0 / L
    if L % 2 == 0:
        w[-1] = 1.0 / L
    return torch.nn.functional.one_hot(index).T.double() * w


def banded_map(bands="all", shared=False, mean=True, power=True):
    """The variants of the affine map in the ablations, as a fit_map for FMC.fit.

    bands   one gain per band. shared uses one gain for all channels
    mean    False keeps the mean of the batch, power=False sets every gain to one
    """
    def fit(x, target_mean, target_power, clip):
        m = AffineMap.fit(x, target_mean, target_power, clip=(0.0, float("inf")))
        index = band_index(x.shape[1], bands).to(x.device)
        weight = band_weights(x.shape[1], index)
        have, want = weight @ (target_power / m.gain ** 2), weight @ target_power
        if shared:
            have, want = have.sum(1, keepdim=True), want.sum(1, keepdim=True)
        gain = (want / have).sqrt().clamp(*clip)[index].expand_as(m.gain) if power else torch.ones_like(m.gain)
        return AffineMap(m.mean, target_mean if mean else m.mean, gain)
    return fit
