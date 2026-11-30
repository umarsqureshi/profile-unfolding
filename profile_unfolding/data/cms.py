"""CMS Open Data dijet experiment.

    truth     X  = pT_gen,1 + pT_gen,2                       (TeV)
    detector  Y1 = pT_cor,1 + pT_cor,2,  Y2 = pT_cor,1 - pT_cor,2
    response  pT_cor = pT_gen + m (pT_rec - pT_gen)

The two jets are the two hardest at generator level, so the event selection
and X do not depend on m. With `jet_order: gen` they are ordered by generator
pT and Y2 is signed; with `jet_order: reco` jet 1 is the leading jet in
pT_cor at the given m, so Y2 >= 0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from profile_unfolding.data.base import Experiment, Nuisance, Observable

MOMENTUM_SCALE = 1000.0  # GeV -> TeV
SUBDATASET = "SIM600_Jet300_pT375-infGeV"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CACHE_DIR = "data/cms"


def resolve_cache_dir(cache_dir: Optional[str] = None) -> str:
    """`$PROFILE_UNFOLDING_CMS_DIR`, else `cache_dir`, else data/cms; relative
    paths are taken relative to the repository root."""
    raw = os.environ.get("PROFILE_UNFOLDING_CMS_DIR") or cache_dir or DEFAULT_CACHE_DIR
    path = os.path.expanduser(os.path.expandvars(str(raw)))
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    return os.path.normpath(path)


def _like(values, constant):
    """`constant` as an array or tensor of the same type as `values`."""
    if isinstance(values, np.ndarray):
        return np.asarray(constant, dtype=values.dtype)
    return values.new_tensor(constant)


@dataclass(frozen=True)
class Standardization:
    """Per-feature shift and scale mapping physical features to network inputs.
    The maps accept numpy arrays or torch tensors."""

    shift_z: np.ndarray
    scale_z: np.ndarray
    shift_x: np.ndarray
    scale_x: np.ndarray

    def __post_init__(self):
        if not (np.all(np.asarray(self.scale_z) > 0)
                and np.all(np.asarray(self.scale_x) > 0)):
            raise ValueError("Standardization scales must be positive, got "
                             f"z={self.scale_z}, x={self.scale_x}")

    def forward(self, z, x):
        return ((z - _like(z, self.shift_z)) / _like(z, self.scale_z),
                (x - _like(x, self.shift_x)) / _like(x, self.scale_x))

    def reverse(self, z, x):
        return (z * _like(z, self.scale_z) + _like(z, self.shift_z),
                x * _like(x, self.scale_x) + _like(x, self.shift_x))


def _weighted_moments(values: np.ndarray, weights: np.ndarray):
    """Per-feature weighted mean and standard deviation."""
    mean = np.average(values, axis=0, weights=weights)
    return mean, np.sqrt(np.average((values - mean) ** 2, axis=0, weights=weights))


@dataclass
class CMSJetsExperiment(Experiment):
    """`jet_gen` / `jet_rec` hold every jet of every event (NaN-padded)."""

    jet_gen: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    jet_rec: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    tilt_scale: float = 1.0
    #: which pT labels jet 1 and jet 2 in Y2: "gen" or "reco" (pT_cor)
    jet_order: str = "gen"

    @property
    def n_events(self) -> int:
        return len(self.jet_gen)

    def pair(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(gen, rec) pT of the two hardest generator-level jets, shape (n, 2)."""
        gen = self.jet_gen[idx]
        rec = self.jet_rec[idx]
        if gen.shape[1] == 2:
            return gen, rec
        key = np.where(np.isnan(gen), -np.inf, gen)
        order = np.argsort(-key, axis=1, kind="stable")[:, :2]
        rows = np.arange(len(order))[:, None]
        return gen[rows, order], rec[rows, order]

    def truth(self, idx: np.ndarray) -> np.ndarray:
        gen, _ = self.pair(idx)
        return gen.sum(axis=1, keepdims=True)

    def simulate(self, idx: np.ndarray, m: np.ndarray) -> np.ndarray:
        gen, rec = self.pair(idx)
        m_col = np.asarray(m, dtype=np.float64).reshape(-1, 1)
        cor = gen + m_col * (rec - gen)
        diff = cor[:, 0] - cor[:, 1]
        if self.jet_order == "reco":
            diff = np.abs(diff)
        return np.column_stack([cor.sum(axis=1), diff])

    def mismatch_weight(self, z_phys: np.ndarray) -> np.ndarray:
        z = np.asarray(z_phys, dtype=np.float64).reshape(-1) / self.tilt_scale
        return z * np.exp(z)

    def standardize(self) -> None:
        """Fit the weighted mean and std on the train splits and rewrite the
        network inputs. `x` is fitted on the Data; `z` on the Simulation, since
        particle-level Data is not observable. `*_phys` stay in physical units."""
        sim_train, data_train = self.subset("sim", "train"), self.subset("data", "train")
        shift_z, scale_z = _weighted_moments(sim_train.z_phys, sim_train.w)
        shift_x, scale_x = _weighted_moments(data_train.x_phys, data_train.w)
        self.standardization = Standardization(shift_z, scale_z, shift_x, scale_x)
        for sample in (self.sim, self.data):
            z, x = self.standardization.forward(sample.z_phys, sample.x_phys)
            sample.z, sample.x = z.astype(np.float32), x.astype(np.float32)

    def describe(self) -> str:
        text = super().describe()
        if self.standardization is None:
            return text
        s = self.standardization
        sim_train, data_train = self.subset("sim", "train"), self.subset("data", "train")
        z_mean, z_std = _weighted_moments(sim_train.z, sim_train.w)
        x_mean, x_std = _weighted_moments(data_train.x, data_train.w)
        return "\n".join([
            text,
            f"  standardization: z shift={s.shift_z} scale={s.scale_z} "
            f"(Simulation train), x shift={s.shift_x} scale={s.scale_x} (Data train)",
            f"  standardized train inputs: z mean={z_mean} std={z_std}, "
            f"x mean={x_mean} std={x_std}",
        ])


def _observables():
    obs_z = (Observable(
        name="pt_sum_gen",
        label=r"$X = p^\mathrm{gen}_{T,1} + p^\mathrm{gen}_{T,2}$ [TeV]",
        compute=lambda z: z[..., 0], unit="TeV", qlims=(0.001, 0.999)),)
    obs_x = (
        Observable(
            name="pt_sum_cor",
            label=r"$Y_1 = p^\mathrm{cor}_{T,1} + p^\mathrm{cor}_{T,2}$ [TeV]",
            compute=lambda x: x[..., 0], unit="TeV"),
        Observable(
            name="pt_diff_cor",
            label=r"$Y_2 = p^\mathrm{cor}_{T,1} - p^\mathrm{cor}_{T,2}$ [GeV]",
            compute=lambda x: x[..., 1] * MOMENTUM_SCALE, unit="GeV",
            xlims=(0.0, 500.0)),
    )
    return obs_z, obs_x


def cache_path(cache_dir: str, n_files: int, pt_lower: float, pt_upper: float,
               eta: float, quality: int) -> str:
    tag = f"jets_a{n_files}_pt{int(pt_lower)}-{int(pt_upper)}_eta{eta}_q{quality}"
    return os.path.join(cache_dir, f"{tag}.npz")


def load_jets(cache_dir: Optional[str] = None, n_files: int = 78,
              pt_lower: float = 500.0, pt_upper: float = 1000.0, eta: float = 2.4,
              quality: int = 2, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(jet_gen, jet_rec) in TeV, shape (n_events, max_jets), NaN-padded.

    The first call downloads the MOD files through energyflow (if missing),
    applies the cuts and caches the jets as a single .npz.
    """
    cache_dir = resolve_cache_dir(cache_dir)
    npz = cache_path(cache_dir, n_files, pt_lower, pt_upper, eta, quality)
    if os.path.exists(npz):
        if verbose:
            print(f"  loading cached jets from {npz}")
        with np.load(npz) as handle:
            return handle["jet_gen"], handle["jet_rec"]

    from energyflow import mod

    os.makedirs(cache_dir, exist_ok=True)
    if verbose:
        print(f"  reading {n_files} CMS Open Data file(s) into {cache_dir}")
    sim = mod.load(
        f"quality>={quality}",
        f"gen_jet_pts >= {pt_lower}",
        f"gen_jet_pts <= {pt_upper}",
        f"abs_gen_jet_eta < {eta}",
        amount=n_files, cache_dir=cache_dir, dataset="sim",
        validate_files=True, store_gens=False, subdatasets=[SUBDATASET],
        verbose=int(verbose))

    gen = np.asarray(sim.gen_jet_pts, dtype=np.float64) / MOMENTUM_SCALE
    rec = np.asarray(sim.jet_pts, dtype=np.float64) / MOMENTUM_SCALE
    keys = np.stack([sim.fns, sim.rns, sim.lbns, sim.evns], axis=1)
    jet_gen, jet_rec = _group_by_event(keys, gen, rec)
    np.savez_compressed(npz, jet_gen=jet_gen, jet_rec=jet_rec)
    if verbose:
        print(f"  cached {len(jet_gen)} events to {npz}")
    return jet_gen, jet_rec


def _group_by_event(keys, gen, rec):
    """Group jets by event (events with >= 2 jets), sorted by descending gen pT."""
    _, event_idx = np.unique(keys, axis=0, return_inverse=True)
    event_idx = event_idx.reshape(-1)
    order = np.lexsort((-gen, event_idx))
    ev = event_idx[order]
    starts = np.flatnonzero(np.concatenate([[True], ev[1:] != ev[:-1]]))
    counts = np.diff(np.append(starts, len(order)))
    keep = counts >= 2
    starts, counts = starts[keep], counts[keep]
    max_jets = int(counts.max())
    slot = np.arange(max_jets)[None, :]
    valid = slot < counts[:, None]
    flat = order[np.clip(starts[:, None] + slot, 0, len(order) - 1)]
    return np.where(valid, gen[flat], np.nan), np.where(valid, rec[flat], np.nan)


def build(cfg, seed: int = 42, verbose: bool = True) -> CMSJetsExperiment:
    nu = cfg.nuisance
    nuisance = Nuisance(
        name=nu.get("name", "m"), nominal=float(nu.nominal),
        true_value=float(nu.true_value), init=float(nu.init),
        train_range=tuple(nu.train_range), search_range=tuple(nu.search_range),
        grid_points=int(nu.grid_points),
        include_anchors=bool(nu.get("include_anchors", False)),
        sim_prior=bool(nu.get("sim_prior", False)))
    jet_gen, jet_rec = load_jets(
        cache_dir=cfg.get("cache_dir", None), n_files=int(cfg.n_files),
        pt_lower=float(cfg.pt_lower), pt_upper=float(cfg.pt_upper),
        eta=float(cfg.eta), quality=int(cfg.quality), verbose=verbose)
    max_events = cfg.get("max_events", None)
    if max_events:
        jet_gen = jet_gen[: int(max_events)]
        jet_rec = jet_rec[: int(max_events)]

    jet_order = str(cfg.get("jet_order", "gen"))
    if jet_order not in ("gen", "reco"):
        raise ValueError(f"experiment.jet_order must be 'gen' or 'reco', got '{jet_order}'")
    obs_z, obs_x = _observables()
    exp = CMSJetsExperiment(
        name="cms", nuisance=nuisance, observables_z=obs_z,
        observables_x=obs_x, jet_gen=jet_gen, jet_rec=jet_rec,
        tilt_scale=float(cfg.get("tilt_scale", 1.0)), jet_order=jet_order)
    exp.build(
        mismatch_mode=str(cfg.mismatch_mode),
        disjoint_pools=bool(cfg.disjoint_pools),
        val_frac=float(cfg.val_frac),
        test_frac=float(cfg.test_frac),
        n_sim=cfg.get("n_sim", None),
        n_data=cfg.get("n_data", None),
        seed=seed,
    )
    if cfg.get("standardize", False):
        exp.standardize()
    return exp
