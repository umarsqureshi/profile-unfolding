"""Closed-form response ratio of the Gaussian experiment.

    w(y2, x; theta_0 -> theta) = (theta_0 / theta)
                                 exp(-(y2 - x)^2 (1/theta^2 - 1/theta_0^2) / 2)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

from profile_unfolding.data import Sample


@dataclass
class GaussianWFunction:
    nominal: float = 1.0
    channel: int = 1
    clip_max: float = 20.0
    clip_min: float = 0.0

    def w_on(self, sample: Sample, m_alt: float) -> np.ndarray:
        m_nom, m_alt = float(self.nominal), float(m_alt)
        z = np.asarray(sample.z_phys, dtype=np.float64)[:, 0]
        y2 = np.asarray(sample.x_phys, dtype=np.float64)[:, self.channel]
        logw = np.log(m_nom / m_alt) \
            - 0.5 * (y2 - z) ** 2 * (1.0 / m_alt ** 2 - 1.0 / m_nom ** 2)
        w = np.exp(np.clip(logw, -50.0, 50.0))
        w = np.nan_to_num(w, nan=1.0, posinf=self.clip_max, neginf=self.clip_min)
        return np.clip(w, self.clip_min, self.clip_max).astype(np.float64)

    def logw_torch(self, z: torch.Tensor, x: torch.Tensor,
                   m_alt: torch.Tensor) -> torch.Tensor:
        """Differentiable log w in `m_alt`, for the theta gradient of Profile RAN
        and Profile AUSSIE."""
        m_nom = torch.full_like(m_alt, float(self.nominal))
        z0 = z[..., :1]
        y2 = x[..., self.channel:self.channel + 1]
        logw = torch.log(m_nom / m_alt) \
            - 0.5 * (y2 - z0) ** 2 * (1.0 / m_alt ** 2 - 1.0 / m_nom ** 2)
        return logw.clamp(float(np.log(max(self.clip_min, 1e-8))),
                          float(np.log(self.clip_max)))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"meta": {"kind": "analytic_gaussian", "nominal": self.nominal,
                             "channel": self.channel, "clip_max": self.clip_max,
                             "clip_min": self.clip_min}}, path)

    @classmethod
    def load(cls, path: str) -> "GaussianWFunction":
        meta = torch.load(path, map_location="cpu", weights_only=False)["meta"]
        return cls(nominal=meta["nominal"], channel=meta["channel"],
                   clip_max=meta["clip_max"], clip_min=meta["clip_min"])
