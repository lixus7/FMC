"""The six model families.

    diffusion_ts     Diffusion-TS, x0-prediction, cosine schedule, T = 500          public code
    transfusion_v    TransFusion, v-prediction, cosine schedule, T = 1000           public code
    pad_ts           PaD-TS, x0-prediction, cosine schedule, T = 250 or 500         public code
    transfusion_x0   TransFusion, x0-prediction, cosine schedule, T = 1000          public code
    conv             DiffWave-style dilated convolutions, v-prediction, T = 1000    this file
    ddpm             pre-norm Transformer, noise prediction, linear schedule        this file

Each model is called as model(x, t) with x (n, L, d) in [-1, 1] and returns what `model.prediction` names. That and
`model.alphas_cumprod` are all that fmc.FMC needs.
"""
import math
import sys
from pathlib import Path

import torch
from torch import nn

PUBLIC = Path(__file__).resolve().parent / "public"               # filled by get_public_code.sh


def public(folder):
    """Put one of the public repositories on the import path."""
    path = PUBLIC / folder
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is missing, run benchmark/get_public_code.sh first")
    if str(path) not in sys.path:
        sys.path.append(str(path))
    return path


def add_schedule(module, betas):
    a2 = torch.cumprod(1.0 - betas.double(), dim=0)
    for name, value in (("betas", betas), ("alphas_cumprod", a2), ("sqrt_alphas_cumprod", a2.sqrt()),
                        ("sqrt_one_minus_alphas_cumprod", (1.0 - a2).sqrt())):
        module.register_buffer(name, value.float())


def noised(model, x0):
    """A random level per sequence and the noised batch, for the training losses below."""
    t = torch.randint(0, len(model.alphas_cumprod), (len(x0),), device=x0.device)
    eps = torch.randn_like(x0)
    alpha = model.sqrt_alphas_cumprod[t].view(-1, 1, 1)
    sigma = model.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
    return t, eps, alpha, sigma, alpha * x0 + sigma * eps


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width))

    def forward(self, t):
        half = self.width // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        angle = t.float()[:, None] * freq[None, :]
        return self.mlp(torch.cat([angle.sin(), angle.cos()], dim=-1))


class DDPM(nn.Module):
    """Pre-norm Transformer encoder that predicts the noise under a linear schedule."""
    prediction = "eps"

    def __init__(self, length, channels, T=1000, width=128, layers=4, heads=4):
        super().__init__()
        add_schedule(self, torch.linspace(1e-4, 0.02, T, dtype=torch.float64))
        self.inp = nn.Linear(channels, width)
        self.pos = nn.Parameter(torch.zeros(1, length, width))
        nn.init.normal_(self.pos, std=0.02)
        self.time = TimeEmbedding(width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, channels)

    def forward(self, x, t):
        return self.out(self.norm(self.body(self.inp(x) + self.pos + self.time(t)[:, None, :])))

    def loss(self, x0):
        t, eps, _, _, xt = noised(self, x0)
        return nn.functional.mse_loss(self(xt, t), eps)


class GatedBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.time = nn.Linear(width, width)
        self.conv = nn.Conv1d(width, 2 * width, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Conv1d(width, 2 * width, 1)

    def forward(self, h, emb):
        gate, filt = self.conv(h + self.time(emb)[:, :, None]).chunk(2, dim=1)
        res, skip = self.mix(torch.sigmoid(gate) * torch.tanh(filt)).chunk(2, dim=1)
        return (h + res) / math.sqrt(2.0), skip


class Conv(nn.Module):
    """Dilated residual convolutions in the style of DiffWave, v-prediction, cosine schedule. The dilations 1, 2, 4, ...
    run twice up to about a quarter of the sequence, so the receptive field covers the whole sequence."""
    prediction = "v"

    def __init__(self, length, channels, T=1000, width=96):
        super().__init__()
        u = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
        f = torch.cos((u + 0.008) / 1.008 * math.pi / 2) ** 2
        add_schedule(self, (1 - f[1:] / f[:-1]).clamp(0, 0.999))
        cycle = max(3, math.ceil(math.log2(length / 4))) + 1
        self.inp = nn.Conv1d(channels, width, 1)
        self.time = TimeEmbedding(width)
        self.blocks = nn.ModuleList([GatedBlock(width, 2 ** (i % cycle)) for i in range(2 * cycle)])
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.SiLU(), nn.Conv1d(width, channels, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, t):
        h, emb, total = self.inp(x.transpose(1, 2)), self.time(t), 0.0
        for block in self.blocks:
            h, skip = block(h, emb)
            total = total + skip
        return self.head(total / math.sqrt(len(self.blocks))).transpose(1, 2)

    def loss(self, x0):
        t, eps, alpha, sigma, xt = noised(self, x0)
        return nn.functional.mse_loss(self(xt, t), alpha * eps - sigma * x0)


class DiffusionTS(nn.Module):
    """The public Diffusion-TS model, with one size rule for every data set."""
    prediction = "x0"

    def __init__(self, length, channels):
        super().__init__()
        public("Diffusion-TS")
        from Models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS
        long = length >= 64
        self.net = Diffusion_TS(
            seq_length=length, feature_size=channels, n_layer_enc=4 if long else 3, n_layer_dec=3 if long else 2,
            d_model=96 if long or channels > 14 else 64, timesteps=500, sampling_timesteps=500, loss_type="l1",
            beta_schedule="cosine", n_heads=4, mlp_hidden_times=4, attn_pd=0.0, resid_pd=0.0, kernel_size=1, padding_size=0)

    alphas_cumprod = property(lambda self: self.net.alphas_cumprod)

    def forward(self, x, t):
        return self.net.output(x, t)

    def loss(self, x0):
        return self.net(x0, target=x0)


class PaDTS(nn.Module):
    """The public PaD-TS network in its two public sizes, one for few and one for many channels."""
    prediction = "x0"

    def __init__(self, length, channels):
        super().__init__()
        public("PaD-TS")
        from gaussian_diffusion_loss import get_named_beta_schedule
        from Model import PaD_TS
        big = channels >= 10
        self.T = 500 if big else 250
        self.net = PaD_TS(hidden_size=256 if big else 128, num_heads=4, n_encoder=1, n_decoder=3, feature_last=True,
                          mlp_ratio=4.0, input_shape=(length, channels))
        add_schedule(self, torch.from_numpy(get_named_beta_schedule("cosine", self.T)))

    def forward(self, x, t):
        return self.net(x, t)


class TransFusion(nn.Module):
    """The public TransFusion model with the defaults of its training script and either prediction target."""

    def __init__(self, length, channels, prediction):
        super().__init__()
        self.prediction = prediction
        path = public("TransFusion") / "ddpm.py"
        import importlib.util
        spec = importlib.util.spec_from_file_location("transfusion_ddpm", path)
        ddpm = sys.modules.get(spec.name) or importlib.util.module_from_spec(spec)
        if spec.name not in sys.modules:
            sys.modules[spec.name] = ddpm
            spec.loader.exec_module(ddpm)
        net = ddpm.TransEncoder(features=channels, latent_dim=256, num_heads=8, num_layers=6)
        self.diff = ddpm.GaussianDiffusion1D(net, seq_length=length, timesteps=1000, objective=f"pred_{prediction}",
                                             loss_type="l2", beta_schedule="cosine")

    alphas_cumprod = property(lambda self: self.diff.alphas_cumprod)

    def forward(self, x, t):
        return self.diff.model(x.transpose(1, 2), t, None).transpose(1, 2)      # the public code puts channels first


FAMILIES = {
    "diffusion_ts": DiffusionTS, "transfusion_v": lambda L, d: TransFusion(L, d, "v"), "pad_ts": PaDTS,
    "transfusion_x0": lambda L, d: TransFusion(L, d, "x0"), "conv": Conv, "ddpm": DDPM}
LABELS = {"diffusion_ts": "Diffusion-TS", "transfusion_v": "TransFusion (v)", "pad_ts": "PaD-TS",
          "transfusion_x0": "TransFusion (x0)", "conv": "Conv", "ddpm": "DDPM"}


def build(family, length, channels):
    return FAMILIES[family](length, channels)


def load(path, device="cpu"):
    """A model saved by train.py, ready for sampling."""
    state = torch.load(path, map_location="cpu")
    model = build(state["family"], state["length"], state["channels"])
    model.load_state_dict(state["model"])
    return model.to(device).eval().requires_grad_(False)
