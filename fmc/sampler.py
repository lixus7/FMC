"""FMC as one object: fit the maps once, check them on validation data, then sample."""
import torch

from .maps import AffineMap, Targets
from .schedule import Schedule, full_grid, time_grid
from .selfcheck import choose
from .solver import solve

MODES = ("plain", "fmc", "fmc+")


class FMC:
    """Forward-marginal calibration of a fast solver for a trained time-series diffusion model.

    network         network(x, t) with states x (n, L, d) and integer levels t (n,), in evaluation mode
    alphas_cumprod  the noise schedule of the model, a table of length T
    train           the training sequences (N, L, d) in the scale the network was trained on
    prediction      what the network returns: "x0", "eps" or "v" (v = alpha eps - sigma x0)
    steps           network evaluations per sample. steps=None visits all T levels
    solver          "unipc", "dpmpp" or "ddim"
    clamp           range of the data, applied to every clean prediction. None switches it off
    clip            range of the gains
    max_batch       largest number of sequences in one call of the network
    """

    def __init__(self, network, alphas_cumprod, train, prediction="x0", steps=20, solver="unipc", clamp=(-1.0, 1.0),
                 clip=(0.5, 2.0), max_batch=None, device=None):
        if prediction not in ("x0", "eps", "v"):
            raise ValueError('prediction must be "x0", "eps" or "v"')
        self.device = torch.device(device if device is not None else train.device)
        self.network, self.prediction, self.solver, self.clamp, self.clip = network, prediction, solver, clamp, clip
        self.schedule = Schedule(alphas_cumprod, self.device)
        self.levels = full_grid(self.schedule.T) if steps is None else time_grid(self.schedule.T, steps)
        self.targets = Targets(train, self.schedule)
        self.shape = tuple(train.shape[1:])
        self.max_batch = max_batch or max(1024, min(16384, 393216 // self.shape[0]))
        self.maps, self.mode = {}, "plain"

    # ------------------------------------------------------------------------------------------------ network
    @torch.no_grad()
    def predict(self, x, t, network_t=None):
        """The clean prediction at level t, before clamping. network_t can show the network another level per sequence."""
        alpha, sigma = self.schedule(t)
        if network_t is None:
            network_t = torch.full((len(x),), t, dtype=torch.long, device=x.device)
        y = torch.cat([self.network(a, b) for a, b in zip(x.split(self.max_batch), network_t.split(self.max_batch))])
        if self.prediction == "eps":
            return (x - sigma * y) / alpha
        return alpha * x - sigma * y if self.prediction == "v" else y

    def denoise(self, x, t):
        """The clean prediction at level t, clamped to the range of the data."""
        x0 = self.predict(x, t)
        return x0 if self.clamp is None else x0.clamp(*self.clamp)

    def noise(self, n, seed):
        """n noise sequences that depend only on the seed, on every device."""
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(n, *self.shape, generator=g).to(self.device)

    # ------------------------------------------------------------------------------------------------ calibration
    def fit(self, n=16384, seed=0, noise=None, places=("pre", "post"), fit_map=AffineMap.fit):
        """Fit all maps on a pilot batch of n noise sequences, once per model. Costs `steps` evaluations per sequence.

        places   where the states are calibrated. places=() leaves them alone and fits the final map only
        fit_map  the rule that turns a batch and its targets into a map
        """
        maps = {}

        def fit_and_apply(place, t, x):
            if place not in places:
                return x
            maps[place, t] = fit_map(x, *self.targets(t), clip=self.clip)
            return maps[place, t](x)

        x = self.noise(n, seed) if noise is None else noise.to(self.device)
        x = solve(self.denoise, self.schedule, x, self.levels, self.solver, fit_and_apply)
        maps["final"] = fit_map(x, *self.targets(-1), clip=self.clip)
        self.maps, self.mode = maps, "fmc" if places else "fmc+"
        return self

    def sample(self, n=None, seed=0, noise=None, mode=None):
        """Draw n sequences, or one for each row of `noise`, with `steps` network evaluations each.

        mode: "plain" (the solver alone), "fmc", "fmc+" (FMC and the final map), or None for the mode chosen by fit or
        self_check.
        """
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "plain" and not self.maps:
            raise RuntimeError("call fit() first")
        x = self.noise(n, seed) if noise is None else noise.to(self.device)
        apply = None if mode == "plain" else lambda place, t, x: self.maps[place, t](x) if (place, t) in self.maps else x
        x = solve(self.denoise, self.schedule, x, self.levels, self.solver, apply)
        if mode == "fmc+":
            x = self.maps["final"](x)
            x = x if self.clamp is None else x.clamp(*self.clamp)
        return x

    def self_check(self, validation, features, n=16384, seed=1, modes=("fmc", "fmc+"), **rule):
        """Choose between the plain solver and the calibrated ones on validation data, and use the choice from now on.

        features  maps sequences (n, L, d) to features (n, D). The distance to the validation data is the Frechet
                  distance of these features. With a TS2Vec encoder this is Context-FID
        modes     the calibrated samplers to consider. Use ("fmc",) for FMC and the default for FMC+
        rule      margin, confidence and replicates of fmc.selfcheck.choose
        """
        noise = self.noise(n, seed)
        real = torch.as_tensor(features(validation.to(self.device)))
        plain = torch.as_tensor(features(self.sample(noise=noise, mode="plain")))
        options = {m: torch.as_tensor(features(self.sample(noise=noise, mode=m))) for m in modes}
        self.mode, report = choose(real, plain, options, seed=seed, **rule)
        return {"mode": self.mode, **report}

    # ------------------------------------------------------------------------------------------------ storage
    def state_dict(self):
        """The fitted maps and the chosen mode, ready for torch.save."""
        return {"mode": self.mode, "levels": self.levels, "maps": {k: (m.mean, m.target_mean, m.gain) for k, m in self.maps.items()}}

    def load_state_dict(self, state):
        if state["levels"] != self.levels:
            raise ValueError("these maps were fitted on another time grid")
        self.mode = state["mode"]
        self.maps = {k: AffineMap(*(v.to(self.device) for v in m)) for k, m in state["maps"].items()}
        return self
