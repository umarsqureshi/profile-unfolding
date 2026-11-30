"""The response ratio w(z, x, nominal -> theta) shared by every profiled method,
and its evaluation on the theta grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from profile_unfolding.data import Experiment


@dataclass
class WGrid:
    """w on the shared theta grid for every Simulation (and Data) event, so all
    profiled methods reweight with identical numbers."""

    thetas: np.ndarray
    w_sim: np.ndarray
    w_data: Optional[np.ndarray]
    nominal: float

    def index_of(self, theta: float) -> int:
        return int(np.argmin(np.abs(self.thetas - theta)))

    def sim_at(self, theta: float) -> np.ndarray:
        return self.w_sim[self.index_of(theta)]

    def summary(self) -> str:
        lines = ["  theta      w_sim: mean   p50    p99    max"]
        for j in range(0, len(self.thetas), max(len(self.thetas) // 6, 1)):
            w = self.w_sim[j]
            p50, p99 = np.percentile(w, [50, 99])
            lines.append(f"  {self.thetas[j]:5.3f}  {w.mean():12.4f} "
                         f"{p50:6.3f} {p99:6.3f} {w.max():6.2f}")
        return "\n".join(lines)


def build_w_grid(wfunc, exp: Experiment, thetas: np.ndarray,
                 winsorize_pct: Optional[float] = 99.0, with_data: bool = True,
                 verbose: bool = True) -> WGrid:
    """Evaluate w on the grid; the Simulation-side w is winsorized per theta."""
    w_sim = np.empty((len(thetas), len(exp.sim)), dtype=np.float32)
    for j, theta in enumerate(thetas):
        w = wfunc.w_on(exp.sim, theta)
        if winsorize_pct:
            w = np.clip(w, 0.0, float(np.percentile(w, winsorize_pct)))
        w_sim[j] = w
    w_data = None
    if with_data:
        w_data = np.empty((len(thetas), len(exp.data)), dtype=np.float32)
        for j, theta in enumerate(thetas):
            w_data[j] = wfunc.w_on(exp.data, theta)
    grid = WGrid(thetas=np.asarray(thetas, dtype=np.float64), w_sim=w_sim,
                 w_data=w_data, nominal=wfunc.nominal)
    if verbose:
        print(grid.summary())
    return grid


def _check_sim_prior(cfg, exp: Experiment) -> None:
    """Only `single_bce` learns w relative to a Simulation drawn from the prior."""
    if exp.nuisance.sim_prior and cfg.topology != "single_bce":
        raise ValueError(f"wfunction.topology '{cfg.topology}' needs the Simulation "
                         "at the nominal value, not nuisance.sim_prior")


def load_wfunction(cfg, path: str, exp: Experiment, device: torch.device):
    _check_sim_prior(cfg, exp)
    if cfg.topology == "analytic_gaussian":
        from profile_unfolding.wfunctions.analytic import GaussianWFunction
        return GaussianWFunction.load(path)
    if cfg.topology == "dual_bce":
        from profile_unfolding.wfunctions.dual_bce import DualBCEWFunction
        return DualBCEWFunction.load(
            path, exp, aggregate=cfg.get("aggregate", None),
            eval_batch_size=int(cfg.get("eval_batch_size", 100_000)), device=device)
    if cfg.topology == "single_bce":
        from profile_unfolding.wfunctions.single_bce import SingleBCEWFunction
        return SingleBCEWFunction.load(
            path, exp, aggregate=cfg.get("aggregate", None),
            eval_batch_size=int(cfg.get("eval_batch_size", 100_000)), device=device,
            clip_max=cfg.get("clip_max", None), clip_min=cfg.get("clip_min", None))
    raise ValueError(f"Unknown wfunction.topology '{cfg.topology}'")


def make_wfunction(cfg, exp: Experiment, device: torch.device, seed: int,
                   verbose: bool = True):
    """The closed-form w (Gaussian) or a freshly trained single- or dual-BCE w."""
    _check_sim_prior(cfg, exp)
    if cfg.topology == "analytic_gaussian":
        from profile_unfolding.wfunctions.analytic import GaussianWFunction
        return GaussianWFunction(nominal=float(exp.nuisance.nominal),
                                 channel=int(cfg.get("channel", 1)),
                                 clip_max=float(cfg.get("clip_max", 20.0)),
                                 clip_min=float(cfg.get("clip_min", 0.0)))
    if cfg.topology == "dual_bce":
        from profile_unfolding.wfunctions.dual_bce import train_dual_w_function
        return train_dual_w_function(exp, cfg, device=device, seed=seed,
                                     verbose=verbose)
    if cfg.topology == "single_bce":
        from profile_unfolding.wfunctions.single_bce import train_single_w_function
        return train_single_w_function(exp, cfg, device=device, seed=seed,
                                       verbose=verbose)
    raise ValueError(f"Unknown wfunction.topology '{cfg.topology}'")
