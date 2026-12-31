"""Checks of the core package that need no data. Run with: pytest"""
import math

import pytest
import torch

from fmc import FMC, AffineMap, Schedule, Targets, choose, frechet_distance, mean_and_power, time_grid

L, D, T = 32, 2, 1000


def schedule():
    return torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), 0)


def colored(n, spectrum, seed):
    """Gaussian sequences with the given power per frequency and a mean profile."""
    g = torch.Generator().manual_seed(seed)
    f = torch.fft.rfft(torch.randn(n, L, D, generator=g, dtype=torch.float64), dim=1) * spectrum.sqrt()[:, None]
    mean = 0.2 * torch.sin(2 * math.pi * torch.arange(L) / L)
    return (torch.fft.irfft(f, n=L, dim=1) + mean[:, None]).float()


def gaussian_denoiser(mean, power, alphas_cumprod):
    """The optimal denoiser for Gaussian data with this mean and power (Proposition 3.1 of the paper)."""
    def network(x, t):
        a2 = alphas_cumprod[t[0]]
        alpha, s2 = a2.sqrt(), 1 - a2
        gain = alpha * power / (a2 * power + s2)
        f = torch.fft.rfft(x.double() - alpha * mean, dim=1) * gain
        return (torch.fft.irfft(f, n=L, dim=1) + mean).float()
    return network


@pytest.fixture(scope="module")
def setup():
    """A denoiser that has learned a spectrum with too little power at high frequencies."""
    k = torch.arange(L // 2 + 1)
    true = 0.3 / (1 + k)
    train, a2 = colored(20000, true, 0), schedule()
    mean, power = mean_and_power(train)
    return train, a2, gaussian_denoiser(mean, power * (1 - 0.6 * k / k[-1])[:, None], a2)


def test_time_grid_is_the_one_in_the_paper():
    assert time_grid(1000, 20) == [999, 900, 806, 717, 633, 554, 481, 413, 350, 292, 239, 192, 150, 113, 81, 54, 33, 17, 6, 0]


@pytest.mark.parametrize("t", [0, 10, 100, 500, 999])
def test_targets_match_noised_data(setup, t):
    train, a2, _ = setup
    s = Schedule(a2)
    alpha, sigma = s(t)
    noised = alpha * train + sigma * torch.randn(train.shape, generator=torch.Generator().manual_seed(t))
    m, p = mean_and_power(noised)
    target_m, target_p = Targets(train, s)(t)
    assert (m - target_m).abs().max() < 0.03
    assert (p / target_p - 1).abs().max() < 0.05


def test_map_reaches_its_targets(setup):
    train, _, _ = setup
    x, (m, p) = 0.8 * train[:5000] + 0.1, mean_and_power(train)
    m2, p2 = mean_and_power(AffineMap.fit(x, m, p)(x))
    assert torch.allclose(m2, m, atol=1e-6) and torch.allclose(p2, p, rtol=1e-4)


@pytest.mark.parametrize("solver, steps, tolerance", [("unipc", 20, .04), ("dpmpp", 20, .05), ("ddim", 200, .04)])
def test_solvers_reach_the_learned_spectrum(setup, solver, steps, tolerance):
    """More steps do not help: every solver ends at the spectrum the network has learned."""
    train, a2, net = setup
    m = FMC(net, a2, train, steps=steps, solver=solver, clamp=None)
    k = torch.arange(L // 2 + 1)
    ratio = mean_and_power(m.sample(8192, mode="plain"))[1] / m.targets.power
    assert (ratio.mean(1) - (1 - 0.6 * k / k[-1])).abs().mean() < tolerance


def test_calibration_restores_the_spectrum(setup):
    train, a2, net = setup
    m = FMC(net, a2, train, clamp=None).fit(16384)
    error = lambda mode: float((mean_and_power(m.sample(16384, seed=1, mode=mode))[1] / m.targets.power).log().abs().mean())
    assert error("plain") > 0.3 and error("fmc") < 0.05 and error("fmc+") < 0.03


def test_samples_do_not_depend_on_the_batch(setup):
    train, a2, net = setup
    m = FMC(net, a2, train).fit(2048)
    noise = m.noise(64, 3)
    assert torch.allclose(m.sample(noise=noise)[:8], m.sample(noise=noise[:8]), atol=1e-5)


def test_predictions_agree(setup):
    train, a2, net = setup
    s = Schedule(a2)

    def eps(x, t):
        alpha, sigma = s(int(t[0]))
        return (x - alpha * net(x, t)) / sigma

    def v(x, t):
        alpha, sigma = s(int(t[0]))
        return alpha * eps(x, t) - sigma * net(x, t)
    samples = [FMC(f, a2, train, prediction=p).sample(32, mode="plain") for f, p in ((net, "x0"), (eps, "eps"), (v, "v"))]
    assert torch.allclose(samples[0], samples[1], atol=1e-3) and torch.allclose(samples[0], samples[2], atol=1e-3)


def test_self_check_keeps_gains_and_rejects_noise():
    g = torch.Generator().manual_seed(0)
    real, x = torch.randn(1000, 8, generator=g), torch.randn(2000, 8, generator=g)
    assert choose(real, 2 * x, {"fmc": x}, replicates=50)[0] == "fmc"
    assert choose(real, x, {"fmc": x + 1e-3}, replicates=50)[0] == "plain"
    assert frechet_distance(real, real) < 1e-9


def test_maps_can_be_saved(setup, tmp_path):
    train, a2, net = setup
    m = FMC(net, a2, train).fit(1024)
    torch.save(m.state_dict(), tmp_path / "maps.pt")
    again = FMC(net, a2, train).load_state_dict(torch.load(tmp_path / "maps.pt"))
    assert torch.equal(m.sample(16), again.sample(16))
