"""The self-check: keep a calibration only if it brings samples closer to held-out real data."""
import torch


def _moments(x):
    m = x.mean(0)
    return m, (x - m).T @ (x - m) / (len(x) - 1)


def _frechet(m1, c1, m2, c2, ridge=1e-9):
    eps = ridge * (torch.trace(c1) + torch.trace(c2)) / (2 * len(c1))      # keeps collinear features stable
    eye = torch.eye(len(c1), dtype=c1.dtype, device=c1.device)
    c1, c2 = c1 + eps * eye, c2 + eps * eye
    w, u = torch.linalg.eigh(c1)
    root = (u * w.clamp_min(0).sqrt()) @ u.T
    mid = root @ c2 @ root
    cross = torch.linalg.eigvalsh((mid + mid.T) / 2).clamp_min(0).sqrt().sum()
    return ((m1 - m2) ** 2).sum() + torch.trace(c1) + torch.trace(c2) - 2 * cross


def frechet_distance(a, b):
    """Frechet distance between Gaussian fits of two feature sets of shape (n, D)."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float(_frechet(*_moments(a), *_moments(b)))


@torch.no_grad()
def bootstrap(real, plain, option, replicates=200, seed=0):
    """How often `option` is closer to `real` than `plain` when the rows are resampled.

    real (m, D), plain and option (n, D) are features on one device. plain and option start from the same noise, so
    each replicate draws the same rows for both.
    """
    real, plain, option = real.double(), plain.double(), option.double()
    g, wins = torch.Generator().manual_seed(int(seed)), 0
    for _ in range(replicates):
        i = torch.randint(0, len(real), (len(real),), generator=g).to(real.device)
        j = torch.randint(0, len(plain), (len(plain),), generator=g).to(real.device)
        r = _moments(real[i])
        wins += bool(_frechet(*r, *_moments(option[j])) < _frechet(*r, *_moments(plain[j])))
    return wins / replicates


def choose(real, plain, options, margin=0.05, confidence=0.95, replicates=200, seed=0):
    """Compare every option with the plain solver and return the name of the best one that passes, or "plain".

    options: dict name -> features. An option passes when its distance is below (1 - margin) times the distance of the
    plain solver and it is closer in at least `confidence` of the bootstrap replicates.
    """
    base = frechet_distance(real, plain)
    report = {"plain": {"distance": base}}
    for name, features in options.items():
        d = frechet_distance(real, features)
        share = bootstrap(real, plain, features, replicates, seed)
        report[name] = {"distance": d, "ratio": d / base, "share": share,
                        "passes": d < (1 - margin) * base and share >= confidence}
    passed = [name for name in options if report[name]["passes"]]
    return min(passed, key=lambda name: report[name]["distance"], default="plain"), report


class RandomConvFeatures:
    """Fixed random convolutions as an encoder that needs no training.

    A light stand-in for the TS2Vec encoder of the paper, enough to run the self-check on a small problem. Each kernel
    gives its share of positive outputs and its maximum, and each channel adds its mean and standard deviation. Every
    feature has unit variance on the reference sequences.
    """

    def __init__(self, reference, kernels=64, seed=0):
        _, L, d = reference.shape
        g = torch.Generator().manual_seed(seed)
        largest = max(0, int(torch.log2(torch.tensor(max(1.0, (L - 1) / 8)))))
        self.dilation = (2 ** torch.randint(0, largest + 1, (kernels,), generator=g)).tolist()
        w = torch.randn(kernels, d, 9, generator=g)
        self.weight = (w - w.mean(2, keepdim=True)).to(reference.device)
        self.bias = self._convolve(reference)[:, :, ::max(1, L // 32)].transpose(0, 1).flatten(1).median(1).values
        self.scale = 1.0
        self.scale = self(reference).std(0).clamp_min(1e-6)

    def _convolve(self, x):
        x = x.float().transpose(1, 2)
        return torch.cat([torch.nn.functional.conv1d(x, self.weight[i:i + 1], padding=4 * k, dilation=k)
                          for i, k in enumerate(self.dilation)], 1)

    @torch.no_grad()
    def __call__(self, x):
        parts = []
        for x in x.split(2048):
            y = self._convolve(x)
            parts.append(torch.cat([(y > self.bias[None, :, None]).float().mean(2), y.amax(2), x.mean(1), x.std(1)], 1))
        return torch.cat(parts) / self.scale
