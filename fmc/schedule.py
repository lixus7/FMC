"""Noise schedule and time grid."""
import torch


class Schedule:
    """The forward process x_t = alpha_t x_0 + sigma_t eps at levels t = 0, ..., T - 1.

    alphas_cumprod: the usual table of a discrete diffusion model, alpha_t ** 2 for t = 0 (almost clean) to
    T - 1 (almost pure noise). Level -1 stands for clean data, with alpha = 1 and sigma = 0.
    """

    def __init__(self, alphas_cumprod, device="cpu"):
        a2 = torch.as_tensor(alphas_cumprod).detach().to(device).double().flatten()
        if not (0 < float(a2.min()) and float(a2.max()) < 1 and bool((a2[1:] < a2[:-1]).all())):
            raise ValueError("alphas_cumprod must fall from almost 1 at t = 0 to almost 0 at t = T - 1")
        self.T = len(a2)
        self.alpha, self.sigma = a2.sqrt(), (1 - a2).sqrt()
        self.lam = 0.5 * (a2.log() - (1 - a2).log())              # log(alpha / sigma), half the log signal-to-noise ratio

    def __call__(self, t):
        """alpha_t and sigma_t as float32 scalars on the device of the schedule."""
        return self.alpha[t].float(), self.sigma[t].float()


def time_grid(T, steps):
    """`steps` levels from T - 1 to 0, uniform in the square root of continuous time between 1 and 1 / T.

    This is the 'time_quadratic' grid of the public DPM-Solver and UniPC code.
    """
    if not 2 <= steps <= T:
        raise ValueError(f"steps must lie between 2 and T = {T}")
    time = torch.linspace(1.0, (1.0 / T) ** 0.5, steps, dtype=torch.float64) ** 2
    levels = []
    for t in (torch.round(time * T).long() - 1).clamp(0, T - 1).tolist():
        t = min(t, levels[-1] - 1) if levels else t              # neighbouring levels must differ
        if t < 0:
            break
        levels.append(t)
    return levels if levels[-1] == 0 else levels + [0]


def full_grid(T):
    """Every level, for the full-length sampler."""
    return list(range(T - 1, -1, -1))
