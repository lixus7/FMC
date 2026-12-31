"""Fast solvers for the probability-flow ODE, with two places where a map can act on the state."""
import torch

SOLVERS = ("unipc", "dpmpp", "ddim")


@torch.no_grad()
def solve(denoise, schedule, x, levels, solver="unipc", on_state=None):
    """Run a solver from pure noise x over the levels and return the clean prediction at the last one.

    denoise(x, t)          the clean prediction of the network for the states x (n, L, d) at level t
    on_state(place, t, x)  returns the state to continue with. It is called from the second level on, with place
                           "pre" before the network evaluation and "post" after the corrector
    solver                 "unipc" is UniPC of order 2 (bh2) in data prediction, "dpmpp" is DPM-Solver++(2M), which
                           is UniPC without the corrector, and "ddim" is the first-order step

    Each level costs one network evaluation.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    lam, past = schedule.lam, []                                 # past: (level, state, clean prediction), newest last
    for i, t in enumerate(levels):
        if i and on_state:
            x = on_state("pre", t, x)
        x0 = denoise(x, t)
        if i == len(levels) - 1:
            return x0
        if i and solver == "unipc":
            x = _correct(schedule, t, x0, past)
        if i and on_state:
            x = on_state("post", t, x)
        s = levels[i + 1]
        (alpha_t, sigma_t), (alpha_s, sigma_s) = schedule(t), schedule(s)
        step = alpha_s * x0 + sigma_s * ((x - alpha_t * x0) / sigma_t)
        if solver != "ddim" and i and s > 0:                     # second order, except for the step into the last level
            h, h_prev = lam[s] - lam[t], lam[t] - lam[past[-1][0]]
            c = schedule.alpha[s] * -torch.expm1(-h) * h / (2 * h_prev)
            step = step + c.float() * (x0 - past[-1][2])
        past = past[-1:] + [(t, x, x0)]
        x = step


def _correct(schedule, t, x0, past):
    """The UniPC corrector: redo the step into level t with the clean prediction x0 found there."""
    lam, alpha, sigma = schedule.lam, schedule.alpha[t], schedule.sigma[t]
    u, x_u, x0_u = past[-1]
    h = lam[t] - lam[u]
    e = -torch.expm1(-h)
    w = alpha * e * 0.5 if len(past) == 1 else alpha * (1 - e / h)
    diff = x0 - x0_u
    out = (sigma / schedule.sigma[u]).float() * x_u + (alpha * e).float() * x0_u + w.float() * diff
    if len(past) == 2:
        v, _, x0_v = past[0]
        h_prev = lam[u] - lam[v]
        c = alpha * (2 - h - (2 + h) * torch.exp(-h)) / (h + h_prev)
        out = out + c.float() * (diff / h.float() - (x0_u - x0_v) / h_prev.float())
    return out
