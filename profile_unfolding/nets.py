"""Networks shared by all methods."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.2),
    "silu": nn.SiLU,
}


class MLP(nn.Module):
    """[Linear -> act -> (norm) -> (dropout)] x depth -> Linear."""

    def __init__(self, dim_in: int, dim_out: int = 1, width: int = 96,
                 depth: int = 3, act: str = "silu", dropout: float = 0.0,
                 norm: Optional[str] = None, spectral_norm: bool = False):
        super().__init__()
        wrap = nn.utils.spectral_norm if spectral_norm else (lambda m: m)
        layers: list[nn.Module] = []
        in_features = dim_in
        for _ in range(depth):
            layers.append(wrap(nn.Linear(in_features, width)))
            layers.append(ACTIVATIONS[act]())
            if norm == "batch":
                layers.append(nn.BatchNorm1d(width, momentum=0.01, eps=1e-3))
            elif norm == "layer":
                layers.append(nn.LayerNorm(width))
            elif norm not in (None, "none"):
                raise ValueError(f"Unknown norm '{norm}'")
            if dropout:
                layers.append(nn.Dropout(dropout))
            in_features = width
        self.backbone = nn.Sequential(*layers)
        self.head = wrap(nn.Linear(in_features, dim_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class RANGenerator(nn.Module):
    """Per-event particle-level weight g(z).

    `log_softplus` is g = 1 + log(softplus(a) + 1/e), which grows only
    logarithmically; `exp` is g = exp(a).  Both give g = 1 at a = 0.
    `softplus` is g = softplus(a), the OmniRAN head.
    """

    INV_E = 0.36787944117144233
    OUTPUTS = ("log_softplus", "exp", "softplus")

    def __init__(self, dim_in: int, width: int = 50, depth: int = 3,
                 dropout: float = 0.0, act: str = "leaky_relu",
                 norm: Optional[str] = "batch", output: str = "log_softplus"):
        super().__init__()
        if output not in self.OUTPUTS:
            raise ValueError(f"ran.generator.output must be one of {self.OUTPUTS}, "
                             f"got '{output}'")
        self.output = output
        self.net = MLP(dim_in, 1, width=width, depth=depth, act=act,
                       dropout=dropout, norm=norm)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.net(z)
        if self.output == "exp":
            return raw.clamp(-30.0, 30.0).exp()
        if self.output == "softplus":
            return F.softplus(raw)
        return 1.0 + torch.log(F.softplus(raw) + self.INV_E)


class RANCritic(nn.Module):
    """Detector-level critic (or BCE discriminator) with its output clamped to
    [-clamp, clamp]; `clamp=None` leaves it unrestricted."""

    def __init__(self, dim_in: int, width: int = 50, depth: int = 3,
                 dropout: float = 0.0, spectral_norm: bool = True,
                 clamp: Optional[float] = 10.0, act: str = "leaky_relu",
                 norm: Optional[str] = "layer"):
        super().__init__()
        self.clamp = clamp
        self.net = MLP(dim_in, 1, width=width, depth=depth, act=act,
                       dropout=dropout, norm=norm, spectral_norm=spectral_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.clamp is None:
            return out
        return torch.clamp(out, -self.clamp, self.clamp)


def build_mlp(cfg, dim_in: int, dim_out: int = 1) -> MLP:
    return MLP(
        dim_in=dim_in,
        dim_out=dim_out,
        width=int(cfg.get("width", 96)),
        depth=int(cfg.get("depth", 3)),
        act=cfg.get("act", "silu"),
        dropout=float(cfg.get("dropout", 0.0) or 0.0),
        norm=cfg.get("norm", None),
        spectral_norm=bool(cfg.get("spectral_norm", False)),
    )


def make_optimizer(params: Sequence[torch.nn.Parameter], cfg) -> torch.optim.Optimizer:
    name = str(cfg.get("name", "adam")).lower()
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    params = list(params)
    match name:
        case "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay,
                                    betas=tuple(cfg.get("betas", (0.9, 0.999))))
        case "radam":
            return torch.optim.RAdam(params, lr=lr, weight_decay=weight_decay,
                                     betas=tuple(cfg.get("betas", (0.9, 0.999))))
        case "rmsprop":
            return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
        case "sgd":
            return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay,
                                   momentum=float(cfg.get("momentum", 0.0)))
        case _:
            raise KeyError(f"Unknown optimizer '{name}'")
