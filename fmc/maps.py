"""Exact targets from the forward process and the affine calibration map."""
import torch


def mean_and_power(x):
    """Mean m (L, d) of a batch x (n, L, d) and the power (K, d) of the fluctuation around it.

    The power at frequency k is E |F(x - m)_k|^2 / L with the unnormalised Fourier transform F along time, so
    unit white noise has power 1 at every frequency.
    """
    x = x.double()
    m = x.mean(0)
    f = torch.fft.rfft(x - m, dim=1)
    return m, (f.real ** 2 + f.imag ** 2).mean(0) / x.shape[1]


class Targets:
    """Mean and power spectrum of the noised training data at every level, computed once from the training set."""

    def __init__(self, train, schedule):
        self.schedule = schedule
        self.mean, self.power = mean_and_power(train.to(schedule.alpha.device))

    def __call__(self, t):
        if t < 0:                                                # clean data
            return self.mean, self.power
        alpha, sigma = self.schedule.alpha[t], self.schedule.sigma[t]
        return alpha * self.mean, alpha ** 2 * self.power + sigma ** 2


class AffineMap:
    """C(x) = target_mean + F^-1( gain * F(x - mean) ), with one gain per frequency and channel."""

    def __init__(self, mean, target_mean, gain):
        self.mean, self.target_mean, self.gain = mean, target_mean, gain

    @classmethod
    def fit(cls, x, target_mean, target_power, clip=(0.5, 2.0)):
        """The map that gives the batch x the target mean and, unless a gain is clipped, the target power."""
        mean, power = mean_and_power(x)
        gain = (target_power / power.clamp_min(1e-300)).sqrt().clamp(*clip)
        return cls(mean, target_mean, gain)

    def __call__(self, x):
        f = torch.fft.rfft(x.double() - self.mean, dim=1) * self.gain
        return (torch.fft.irfft(f, n=x.shape[1], dim=1) + self.target_mean).to(x.dtype)
