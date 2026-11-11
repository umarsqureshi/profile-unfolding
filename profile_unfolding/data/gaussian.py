"""Two-channel Gaussian experiment.

    truth     X ~ N(mu, sigma)
    detector  Y1 = X + s1 Z1,  Y2 = X + theta Z2

Z1 and Z2 are drawn once per event, so the response can be re-evaluated at any
theta on the same events. The Generation/Truth mismatch is the exponential tilt
between N(mc_mean, sigma) and N(data_mean, sigma).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from profile_unfolding.data.base import Experiment, Nuisance, Observable


@dataclass
class GaussianExperiment(Experiment):
    x_truth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z1: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z2: np.ndarray = field(default_factory=lambda: np.zeros(0))
    noise_std_ch1: float = 1.0
    truth_std: float = 1.0
    #: mean the pool is generated at, and the mean the tilt moves it to
    pool_mean: float = 0.0
    tilt_target: float = 0.8

    @property
    def n_events(self) -> int:
        return len(self.x_truth)

    def truth(self, idx: np.ndarray) -> np.ndarray:
        return self.x_truth[idx].reshape(-1, 1)

    def simulate(self, idx: np.ndarray, m: np.ndarray) -> np.ndarray:
        x = self.x_truth[idx]
        m = np.asarray(m, dtype=np.float64).reshape(-1)
        y1 = x + self.noise_std_ch1 * self.z1[idx]
        y2 = x + m * self.z2[idx]
        return np.column_stack([y1, y2])

    def mismatch_weight(self, z_phys: np.ndarray) -> np.ndarray:
        z = np.asarray(z_phys, dtype=np.float64).reshape(-1)
        shift = (self.tilt_target - self.pool_mean) / self.truth_std ** 2
        return np.exp(np.clip(shift * z, -50.0, 50.0))


def _observables():
    obs_z = (Observable(name="x_truth", label=r"$X$",
                        compute=lambda z: z[..., 0]),)
    obs_x = (
        Observable(name="y1", label=r"$Y_1 = X + Z_1$", compute=lambda x: x[..., 0]),
        Observable(name="y2", label=r"$Y_2 = X + \theta Z_2$",
                   compute=lambda x: x[..., 1]),
    )
    return obs_z, obs_x


def build(cfg, seed: int = 42, verbose: bool = True) -> GaussianExperiment:
    nu = cfg.nuisance
    nuisance = Nuisance(
        name=nu.get("name", "theta"), nominal=float(nu.nominal),
        true_value=float(nu.true_value), init=float(nu.init),
        train_range=tuple(nu.train_range), search_range=tuple(nu.search_range),
        grid_points=int(nu.grid_points),
        include_anchors=bool(nu.get("include_anchors", True)),
        sim_prior=bool(nu.get("sim_prior", False)))

    n = int(cfg.n_events)
    mc_mean = float(cfg.mc_mean)
    data_mean = float(cfg.data_mean)
    truth_std = float(cfg.truth_std)
    mode = str(cfg.mismatch_mode)
    # the untilted side is drawn directly; the other is tilted onto its mean
    if mode == "resample_sim":
        pool_mean, tilt_target = data_mean, mc_mean
    elif mode == "weight_data":
        pool_mean, tilt_target = mc_mean, data_mean
    else:
        raise ValueError(f"Unknown mismatch_mode '{mode}'")

    rng = np.random.default_rng(seed + 104729)
    x_truth = rng.normal(pool_mean, truth_std, size=n)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)

    obs_z, obs_x = _observables()
    exp = GaussianExperiment(
        name="gaussian", nuisance=nuisance, observables_z=obs_z,
        observables_x=obs_x, x_truth=x_truth, z1=z1, z2=z2,
        noise_std_ch1=float(cfg.noise_std_ch1), truth_std=truth_std,
        pool_mean=pool_mean, tilt_target=tilt_target)
    if verbose:
        print(f"  two-channel Gaussian: {n} events, X ~ N({pool_mean:g}, "
              f"{truth_std:g}) tilted to N({tilt_target:g}, {truth_std:g}) "
              f"[{mode}], theta {nuisance.nominal:g} -> {nuisance.true_value:g}")
    return exp.build(
        mismatch_mode=mode,
        disjoint_pools=bool(cfg.disjoint_pools),
        val_frac=float(cfg.val_frac),
        test_frac=float(cfg.test_frac),
        n_sim=cfg.get("n_sim", None),
        n_data=cfg.get("n_data", None),
        seed=seed,
    )
