"""The experiment container shared by every method.

A concrete experiment supplies a pool of generator-level events, a response
`simulate(idx, m)` at any nuisance value `m`, the truth features and the weight
that makes the Truth spectrum differ from the Generation. The Simulation/Data
samples and the train/val/test splits are built here, identically for all
methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np


@dataclass
class Nuisance:
    """The scalar nuisance parameter.

    `train_range` is what the w-function is trained on, `search_range` what is
    profiled over. With `include_anchors`, the nominal, initial and true values
    are inserted into the grid when the uniform spacing misses them. The
    Simulation is at the nominal value, or with `sim_prior` at a value drawn
    per event from U(train_range), which must then contain the search range.
    """

    name: str = "m"
    nominal: float = 1.0
    true_value: float = 1.7
    init: float = 1.0
    train_range: tuple[float, float] = (0.5, 2.0)
    search_range: tuple[float, float] = (0.5, 2.0)
    grid_points: int = 31
    include_anchors: bool = True
    sim_prior: bool = False

    def __post_init__(self):
        lo, hi = self.train_range
        if self.sim_prior and not lo <= min(self.search_range) <= max(self.search_range) <= hi:
            raise ValueError(f"sim_prior needs search_range {self.search_range} "
                             f"inside train_range {self.train_range}")

    @property
    def anchors(self) -> tuple[float, ...]:
        lo, hi = self.search_range
        return tuple(v for v in (self.nominal, self.init, self.true_value)
                     if lo <= v <= hi)

    @property
    def grid(self) -> np.ndarray:
        lo, hi = self.search_range
        grid = np.linspace(lo, hi, self.grid_points)
        if not self.include_anchors:
            return grid
        tol = 1e-6 * max((hi - lo) / max(self.grid_points - 1, 1), 1e-12)
        for value in self.anchors:
            close = np.abs(grid - value) <= tol
            if close.any():
                grid[np.argmax(close)] = value
            else:
                grid = np.insert(grid, int(np.searchsorted(grid, value)), value)
        return grid

    def on_grid(self, value: float) -> bool:
        return bool(np.any(self.grid == value))

    def nearest_grid_value(self, value: float) -> float:
        grid = self.grid
        return float(grid[int(np.argmin(np.abs(grid - value)))])


@dataclass
class Observable:
    name: str
    label: str
    compute: Callable[[np.ndarray], np.ndarray]
    unit: str = ""
    #: fixed (lo, hi) binning range; otherwise the `qlims` quantiles of the sample
    xlims: Optional[tuple[float, float]] = None
    qlims: tuple[float, float] = (0.005, 0.995)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(self.compute(values), dtype=np.float64).reshape(-1)


@dataclass
class Sample:
    """One population of events. `z`/`x` are the network inputs (float32),
    `z_phys`/`x_phys` the same features in float64 for metrics and plots."""

    z: np.ndarray
    x: np.ndarray
    m: np.ndarray
    w: np.ndarray
    z_phys: np.ndarray
    x_phys: np.ndarray
    idx: np.ndarray
    name: str = ""

    def __len__(self) -> int:
        return len(self.z)

    def __getitem__(self, sel) -> "Sample":
        sel = np.asarray(sel)
        return replace(self, z=self.z[sel], x=self.x[sel], m=self.m[sel],
                       w=self.w[sel], z_phys=self.z_phys[sel],
                       x_phys=self.x_phys[sel], idx=self.idx[sel])

    @property
    def dim_z(self) -> int:
        return self.z.shape[1]

    @property
    def dim_x(self) -> int:
        return self.x.shape[1]


@dataclass
class Experiment(ABC):
    name: str
    nuisance: Nuisance
    sim: Sample = field(init=False)
    data: Sample = field(init=False)
    splits: dict[str, dict[str, np.ndarray]] = field(init=False, default_factory=dict)
    observables_z: tuple[Observable, ...] = ()
    observables_x: tuple[Observable, ...] = ()
    standardization: Optional[object] = field(init=False, default=None)
    mismatch_mode: Optional[str] = field(init=False, default=None)

    @property
    @abstractmethod
    def n_events(self) -> int:
        """Number of generator-level events in the pool."""

    @abstractmethod
    def truth(self, idx: np.ndarray) -> np.ndarray:
        """Particle-level features, shape (len(idx), dim_z)."""

    @abstractmethod
    def simulate(self, idx: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Detector-level features at nuisance value `m`, shape (len(idx), dim_x)."""

    @abstractmethod
    def mismatch_weight(self, z_phys: np.ndarray) -> np.ndarray:
        """Unnormalised weight defining the Generation/Truth mismatch."""

    def truth_ratio(self, z_phys: np.ndarray) -> np.ndarray:
        """nu*(z), unnormalised: the truth-level weight that takes the
        Simulation to the Data truth."""
        tilt = self.mismatch_weight(z_phys)
        if self.mismatch_mode == "resample_sim":
            return 1.0 / tilt
        if self.mismatch_mode == "weight_data":
            return tilt
        raise ValueError(f"truth_ratio needs a built experiment, got "
                         f"mismatch_mode={self.mismatch_mode!r}")

    def build(self, mismatch_mode: str, disjoint_pools: bool, val_frac: float,
              test_frac: float, n_sim: Optional[int] = None,
              n_data: Optional[int] = None, seed: int = 42) -> "Experiment":
        """Draw the Simulation and Data samples and their splits.

        `resample_sim` importance-resamples the Simulation with the mismatch
        weight; `weight_data` gives the Data events that weight instead.
        """
        rng = np.random.default_rng(seed)
        pool = rng.permutation(self.n_events)
        if disjoint_pools:
            half = len(pool) // 2
            sim_pool, data_pool = pool[:half], pool[half:]
        else:
            sim_pool = data_pool = pool
        if n_data is not None:
            data_pool = data_pool[: int(n_data)]
        n_sim = len(sim_pool) if n_sim is None else int(n_sim)

        nominal, true_value = self.nuisance.nominal, self.nuisance.true_value
        if mismatch_mode == "resample_sim":
            tilt = self.mismatch_weight(self.truth(sim_pool))
            sim_idx = rng.choice(sim_pool, size=n_sim, replace=True,
                                 p=tilt / tilt.sum())
            sim_w = np.ones(n_sim)
            data_idx = data_pool
            data_w = np.ones(len(data_idx))
        elif mismatch_mode == "weight_data":
            sim_idx = sim_pool[:n_sim]
            sim_w = np.ones(len(sim_idx))
            data_idx = data_pool
            tilt = self.mismatch_weight(self.truth(data_idx))
            data_w = tilt / tilt.mean()
        else:
            raise ValueError(f"Unknown mismatch_mode '{mismatch_mode}'")

        self.mismatch_mode = mismatch_mode
        self.splits = {
            "sim": _make_split(len(sim_idx), val_frac, test_frac, rng),
            "data": _make_split(len(data_idx), val_frac, test_frac, rng),
        }
        # drawn last, so the events and splits do not depend on sim_prior
        m_sim = (rng.uniform(*self.nuisance.train_range, size=(len(sim_idx), 1))
                 if self.nuisance.sim_prior else np.full((len(sim_idx), 1), nominal))
        m_dat = np.full((len(data_idx), 1), true_value)
        self.sim = self._sample(sim_idx, m_sim, sim_w, "sim")
        self.data = self._sample(data_idx, m_dat, data_w, "data")
        return self

    def _sample(self, idx, m, w, name) -> Sample:
        z_phys = self.truth(idx)
        x_phys = self.simulate(idx, m[:, 0])
        return Sample(z=np.asarray(z_phys, np.float64).astype(np.float32),
                      x=np.asarray(x_phys, np.float64).astype(np.float32),
                      m=m.astype(np.float32), w=w.astype(np.float64),
                      z_phys=z_phys, x_phys=x_phys, idx=idx, name=name)

    def split_idx(self, which: str, split: str) -> np.ndarray:
        if split in ("all", None):
            return np.arange(len(getattr(self, which)))
        if split == "fit":
            return np.sort(np.concatenate([
                self.splits[which]["train"], self.splits[which]["val"]]))
        return self.splits[which][split]

    def subset(self, which: str, split: str) -> Sample:
        return getattr(self, which)[self.split_idx(which, split)]

    def describe(self) -> str:
        nu = self.nuisance
        lines = [
            f"Experiment '{self.name}'",
            f"  sim : {len(self.sim):>8d} events  data: {len(self.data):>8d} events",
            f"  nuisance {nu.name}: nominal={nu.nominal} true={nu.true_value} "
            f"init={nu.init} search_range={nu.search_range} "
            f"({len(nu.grid)} grid points, true value "
            f"{'on' if nu.on_grid(nu.true_value) else 'off'} the grid)",
            "  splits: " + ", ".join(
                f"{k}={len(v)}" for k, v in self.splits["sim"].items()),
        ]
        if nu.sim_prior:
            lines.insert(3, f"  Simulation {nu.name} ~ U{nu.train_range} per event")
        return "\n".join(lines)


def _make_split(n: int, val_frac: float, test_frac: float,
                rng: np.random.Generator) -> dict[str, np.ndarray]:
    perm = rng.permutation(n)
    n_test = int(round(test_frac * n))
    n_val = int(round(val_frac * n))
    return {"train": np.sort(perm[n_test + n_val:]),
            "val": np.sort(perm[n_test:n_test + n_val]),
            "test": np.sort(perm[:n_test])}
