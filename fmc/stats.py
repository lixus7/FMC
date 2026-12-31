"""The two bias measures of the paper."""
import torch

from .maps import mean_and_power


def mean_shift(x, train):
    """Root mean square difference of the mean profiles, in units of the standard deviation of the training data."""
    m, target = x.double().mean(0), train.double().mean(0)
    return float((m - target).pow(2).mean().sqrt() / (train.double() - target).pow(2).mean().sqrt())


def spectral_error(x, train):
    """Mean of |log(P_generated / P_training)| over frequencies and channels."""
    return float((mean_and_power(x)[1] / mean_and_power(train)[1]).log().abs().mean())


def power_ratio(x, train):
    """Total power of the fluctuation relative to the training data."""
    def total(z):
        p = mean_and_power(z)[1].clone()
        p[1:(z.shape[1] + 1) // 2] *= 2                           # these frequencies stand for a conjugate pair
        return p.sum()
    return float(total(x) / total(train))
