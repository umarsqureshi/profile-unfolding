"""The nuisance-parameter estimator shared by every profiled method.

    Q(theta) = E_data[ log w(z, x, nominal -> theta) ]  (- optional Gaussian prior)

maximised on the shared grid. Q is maximal at the Data's true nuisance value
(Gibbs' inequality). It uses the Data's particle-level values, so it is a
closure-test estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from profile_unfolding.wfunctions import WGrid

EPS = 1e-14


@dataclass
class ThetaProfiler:
    grid: WGrid
    data_weights: Optional[np.ndarray] = None
    penalty_center: Optional[float] = None
    penalty_sigma: float = 1.0
    #: Data events the estimator may use (train + val by default)
    data_idx: Optional[np.ndarray] = None

    @property
    def thetas(self) -> np.ndarray:
        return self.grid.thetas

    def q_values(self) -> np.ndarray:
        w_data = self.grid.w_data
        if self.data_idx is not None:
            w_data = w_data[:, self.data_idx]
        log_w = np.log(np.clip(w_data, EPS, None))
        if self.data_weights is None:
            q = log_w.mean(axis=1)
        else:
            weights = np.asarray(self.data_weights, dtype=np.float64)
            if self.data_idx is not None:
                weights = weights[self.data_idx]
            q = (log_w * weights).sum(axis=1) / weights.sum()
        if self.penalty_center is not None:
            q = q - 0.5 * ((self.thetas - self.penalty_center) / self.penalty_sigma) ** 2
        return q

    def best(self) -> tuple[float, np.ndarray]:
        q = self.q_values()
        return float(self.thetas[int(np.argmax(q))]), q

    def scan_table(self) -> str:
        theta, q = self.best()
        rows = ["    theta      Q"]
        step = max(len(self.thetas) // 8, 1)
        for j in range(0, len(self.thetas), step):
            mark = " <-" if j == int(np.argmax(q)) else ""
            rows.append(f"    {self.thetas[j]:5.3f}  {q[j]:+.5f}{mark}")
        rows.append(f"    argmax theta = {theta:.4f}")
        return "\n".join(rows)
