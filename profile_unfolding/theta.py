"""The M-step of Profile OmniFold (Zhu et al., arXiv:2302.05390, and the
original implementation of arXiv:2512.07074):

    Q(theta) = sum_i a_i log w(z_i, x_i, theta) / sum_i a_i ,

maximised over a grid of theta values. The sum runs over Simulation events i,
and a_i are the posterior weights of the current iteration: the pull weights
times w(theta_n) times the sample weight. They weight the Simulation pairs to
p_data(x) p_model(z | x), so the Data enter only through their detector-level
values.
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
    #: Simulation events of the M-step (train + val by default)
    sim_idx: Optional[np.ndarray] = None

    @property
    def thetas(self) -> np.ndarray:
        return self.grid.thetas

    def q_values(self, posterior_w: np.ndarray) -> np.ndarray:
        """Q(theta) on the grid for posterior weights a_i on every Simulation
        event (only those in sim_idx are used)."""
        a = np.asarray(posterior_w, dtype=np.float64)
        w_sim = self.grid.w_sim
        if self.sim_idx is not None:
            a, w_sim = a[self.sim_idx], w_sim[:, self.sim_idx]
        q = np.empty(len(self.thetas))
        for j in range(len(self.thetas)):      # row by row: w_sim is (n_theta, n_sim)
            q[j] = np.dot(np.log(np.clip(w_sim[j].astype(np.float64), EPS, None)), a)
        return q / max(a.sum(), 1e-300)

    def best(self, posterior_w: np.ndarray) -> tuple[float, np.ndarray]:
        q = self.q_values(posterior_w)
        return float(self.thetas[int(np.argmax(q))]), q
