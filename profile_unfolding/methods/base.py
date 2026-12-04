"""Interface shared by every method.

A method receives a `RunContext` (experiment, w-function, w-grid and theta
profiler, shared by all methods) and returns particle-level log weights for
every Simulation event; evaluation happens centrally.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from profile_unfolding.config import Config
from profile_unfolding.data import Experiment, Sample
from profile_unfolding.theta import ThetaProfiler
from profile_unfolding.training import TensorLoader, to_tensor
from profile_unfolding.wfunctions import WGrid


@dataclass
class RunContext:
    exp: Experiment
    device: torch.device
    seed: int = 0
    run_index: int = 0
    wfunc: Optional[object] = None
    wgrid: Optional[WGrid] = None
    profiler: Optional[ThetaProfiler] = None
    verbose: bool = True
    #: objects shared by the methods of one run (the AUSSIE classifier)
    cache: dict = field(default_factory=dict)

    def log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def response_weights(self, theta: float) -> np.ndarray:
        """w(theta) for every Simulation event, from the shared grid."""
        return self.wgrid.sim_at(theta).astype(np.float64)


@dataclass
class MethodResult:
    logw_truth: np.ndarray
    theta: Optional[float] = None
    theta_history: list[float] = field(default_factory=list)
    seconds: float = 0.0
    diagnostics: dict = field(default_factory=dict)
    #: per-candidate log weights (ran.export_variants); not saved
    variants: dict = field(default_factory=dict)

    @property
    def weights(self) -> np.ndarray:
        return np.exp(np.asarray(self.logw_truth, dtype=np.float64))

    def normalised_weights(self, idx: Optional[np.ndarray] = None) -> np.ndarray:
        w = self.weights
        if idx is not None:
            w = w[idx]
        return w / max(w.mean(), 1e-12)


class Method(ABC):
    def __init__(self, cfg: Config, key: str, label: str, profile: bool):
        self.cfg = cfg
        self.key = key
        self.label = label
        self.profile = profile

    @abstractmethod
    def fit(self, ctx: RunContext) -> MethodResult:
        """Run the method once and return particle-level log weights."""

    def theta_init(self, ctx: RunContext) -> float:
        nu = ctx.exp.nuisance
        if not self.profile:
            return nu.nominal
        return nu.nearest_grid_value(float(self.cfg.get("theta_init", nu.init)))

    def profile_theta(self, ctx: RunContext) -> float:
        return ctx.profiler.best()[0]

    @torch.no_grad()
    def predict_logw(self, module: nn.Module, sample: Sample,
                     device: torch.device, batch_size: int = 200_000) -> np.ndarray:
        """A network's output (read as log w) on every event of `sample`."""
        module.eval()
        z = to_tensor(sample.z, device)
        chunks = [module(z_b).squeeze(-1).cpu().numpy()
                  for (z_b,) in TensorLoader([z], batch_size, shuffle=False)]
        return np.concatenate(chunks).astype(np.float64)
