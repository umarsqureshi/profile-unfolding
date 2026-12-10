"""Interface shared by every method.

A method receives a `RunContext` (the experiment and the w-function, shared by
all methods) and returns particle-level log weights for every Simulation
event; evaluation happens centrally.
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
from profile_unfolding.training import TensorLoader, to_tensor
from profile_unfolding.wfunctions import WGrid, build_w_grid, sim_row


@dataclass
class RunContext:
    exp: Experiment
    device: torch.device
    seed: int = 0
    run_index: int = 0
    wfunc: Optional[object] = None
    #: per-theta winsorization of the Simulation-side w (wfunction.winsorize_pct)
    winsorize_pct: Optional[float] = 99.0
    verbose: bool = True
    #: w tabulated on theta grids, built on first use and shared by every run of
    #: one job (run.py passes the same dict to each run's context)
    tables: dict = field(default_factory=dict)

    def log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def w_exact(self, theta: float) -> np.ndarray:
        """w(theta) for every Simulation event at theta itself, winsorized as in
        every table."""
        return sim_row(self.wfunc, self.exp, theta, self.winsorize_pct).astype(np.float64)

    def w_table(self, thetas) -> WGrid:
        """w on a grid of theta values for every Simulation event."""
        thetas = np.asarray(thetas, dtype=np.float64)
        key = tuple(float(t) for t in thetas)
        if key not in self.tables:
            self.tables[key] = build_w_grid(self.wfunc, self.exp, thetas,
                                            winsorize_pct=self.winsorize_pct,
                                            verbose=self.verbose)
        return self.tables[key]

    def w_nearest(self, theta: float) -> np.ndarray:
        """w for every Simulation event at the point of the experiment's theta
        grid (experiment.nuisance.search_range, grid_points) nearest to theta."""
        return self.w_table(self.exp.nuisance.grid).sim_at(theta).astype(np.float64)


@dataclass
class MethodResult:
    logw_truth: np.ndarray
    theta: Optional[float] = None
    theta_history: list[float] = field(default_factory=list)
    seconds: float = 0.0
    diagnostics: dict = field(default_factory=dict)
    #: per-candidate log weights (Profile OmniFold: one per start); not saved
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
        """The nominal value unprofiled; the configured start profiled."""
        nu = ctx.exp.nuisance
        if not self.profile:
            return nu.nominal
        return float(self.cfg.get("theta_init", nu.init))

    @torch.no_grad()
    def predict_logw(self, module: nn.Module, sample: Sample,
                     device: torch.device, batch_size: int = 200_000) -> np.ndarray:
        """A network's output (read as log w) on every event of `sample`."""
        module.eval()
        z = to_tensor(sample.z, device)
        chunks = [module(z_b).squeeze(-1).cpu().numpy()
                  for (z_b,) in TensorLoader([z], batch_size, shuffle=False)]
        return np.concatenate(chunks).astype(np.float64)
