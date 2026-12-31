"""Forward-marginal calibration (FMC) for time-series diffusion models."""
from .maps import AffineMap, Targets, mean_and_power
from .sampler import FMC
from .schedule import Schedule, full_grid, time_grid
from .selfcheck import RandomConvFeatures, choose, frechet_distance
from .solver import solve
from .stats import mean_shift, power_ratio, spectral_error

__version__ = "1.0.0"
__all__ = ["FMC", "AffineMap", "Targets", "mean_and_power", "Schedule", "time_grid", "full_grid", "solve", "choose",
           "frechet_distance", "RandomConvFeatures", "mean_shift", "spectral_error", "power_ratio"]
