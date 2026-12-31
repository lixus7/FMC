"""Context-FID: the Frechet distance between real and generated sequences in the feature space of a TS2Vec encoder."""
import random

import numpy as np
import torch
from scipy.linalg import sqrtm

from families import public


class Encoder:
    """The TS2Vec encoder of Context-FID, fitted once per data set on the validation part."""

    def __init__(self, channels, device):
        public("Diffusion-TS")
        from Models.ts2vec.ts2vec import TS2Vec
        self.model = TS2Vec(input_dims=channels, device=str(device), batch_size=8, lr=0.001, output_dims=320,
                            max_train_length=3000)

    def fit(self, val, seed=972101):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model.fit(val, n_iters=200 if val.size <= 100000 else 600, verbose=False)
        return self

    def save(self, path):
        self.model.save(str(path))

    def load(self, path):
        self.model.load(str(path))
        return self

    def __call__(self, x):
        """Features (n, 320) of sequences in [0, 1]."""
        return self.model.encode(np.asarray(x, dtype=np.float32), encoding_window="full_series", batch_size=256)


def context_fid(a, b):
    """The usual formula with a matrix square root. Raises an error when the square root is numerically unstable."""
    m1, c1 = a.mean(0), np.atleast_2d(np.cov(a, rowvar=False))
    m2, c2 = b.mean(0), np.atleast_2d(np.cov(b, rowvar=False))
    product = c1 @ c2
    root = sqrtm(product)
    residual = np.linalg.norm(root.real @ root.real - product) / max(np.linalg.norm(product), np.finfo(float).tiny)
    if not np.isfinite(root).all() or np.abs(root.imag).max() > 1e-6 or residual > 1e-6:
        raise FloatingPointError("unstable matrix square root")
    return max(0.0, float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * root.real)))
