"""Learned response ratio from a single BCE classifier per ensemble member.

The classifier separates detector events at the reference response, that of
the Simulation, from events at response theta, on the same truth events and
with theta labelling both:

    log w(z, x, theta) = g(z, x, theta) - g(z, x, nominal)

Both classes share the truth distribution, so no second network has to divide
out a truth-level ratio. The subtraction makes w(nominal) = 1 exactly and
cancels any error of g that does not depend on theta. The members of the
ensemble are combined by the median (or the mean) of their ratios, and the
interface also takes physical units.

With `nuisance.sim_prior` the reference is the Simulation averaged over the
prior pi = U(train_range), so w = p(x | z, theta) / p_pi(x | z) = exp g,
without the subtraction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from profile_unfolding.data import Experiment, Sample
from profile_unfolding.nets import build_mlp, make_optimizer
from profile_unfolding.training import EarlyStopper

DEFAULT_NET = {"width": 50, "depth": 3, "act": "silu", "norm": "layer", "dropout": 0.0}


class ResponseNetwork(nn.Module):
    """log w(z, x, theta), optionally relative to g at the nominal response."""

    def __init__(
        self,
        dim_z: int,
        dim_x: int,
        nominal: float,
        net_cfg: dict,
        subtract_reference: bool = True,
        standardization: Optional[object] = None,
    ):
        super().__init__()
        if subtract_reference and (
            net_cfg.get("norm") == "batch" or net_cfg.get("dropout")
        ):
            # in training the two passes of g would not cancel
            raise ValueError(
                "wfunction.subtract_reference needs a deterministic "
                "network: no batch norm and no dropout"
            )
        self.g = build_mlp(net_cfg, dim_z + dim_x + 1, 1)
        self.nominal = float(nominal)
        self.subtract_reference = subtract_reference
        self.standardization = standardization

    def forward(
        self, z: torch.Tensor, x: torch.Tensor, theta: torch.Tensor
    ) -> torch.Tensor:
        if self.standardization is not None:
            z, x = self.standardization.forward(z, x)
        out = self.g(torch.cat([x, z, theta], dim=1))
        if self.subtract_reference:
            reference = torch.full_like(theta, self.nominal)
            out = out - self.g(torch.cat([x, z, reference], dim=1))
        return out


def _bce(model, z, x_ref, x_alt, theta) -> torch.Tensor:
    """BCE between x at the reference response (0) and at response theta (1)."""
    logits = model(
        torch.cat([z, z]), torch.cat([x_ref, x_alt]), torch.cat([theta, theta])
    ).squeeze(-1)
    labels = torch.cat([torch.zeros(len(z)), torch.ones(len(z))]).to(logits)
    return F.binary_cross_entropy_with_logits(logits, labels)


def _to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)


def _fit(
    model,
    exp: Experiment,
    z,
    x_nom,
    train_idx,
    val_idx,
    cfg,
    device,
    rng: np.random.RandomState,
    verbose: bool,
) -> None:
    """BCE with theta redrawn every batch and early stopping on a fixed set of
    validation thetas; restores the best epoch. Without `x_nom` the reference
    events are drawn from the prior, like theta."""
    lo, hi = exp.nuisance.train_range
    n_batch = max(int(cfg.batch_size) // 2, 1)  # each event gives two rows
    max_epoch, patience = int(cfg.epochs), int(cfg.patience)
    eval_batch = int(cfg.get("eval_batch_size", 100_000))
    optimizer = make_optimizer(model.parameters(), cfg.optimizer)
    stopper = EarlyStopper(patience=patience)

    def reference(idx):
        if x_nom is not None:
            return x_nom[idx]
        return _to_device(exp.simulate(idx, rng.uniform(lo, hi, len(idx))), device)

    theta_val = rng.uniform(lo, hi, len(val_idx))
    x_alt_val = _to_device(exp.simulate(val_idx, theta_val), device)
    theta_val = _to_device(theta_val.reshape(-1, 1), device)
    x_ref_val = reference(val_idx)

    for epoch in range(max_epoch):
        model.train()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), n_batch):
            idx = order[start : start + n_batch]
            theta = rng.uniform(lo, hi, len(idx))
            x_alt = _to_device(exp.simulate(idx, theta), device)
            loss = _bce(
                model,
                z[idx],
                reference(idx),
                x_alt,
                _to_device(theta.reshape(-1, 1), device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(val_idx), eval_batch):
                idx = val_idx[start : start + eval_batch]
                stop = start + len(idx)
                total += (
                    len(idx)
                    * _bce(
                        model,
                        z[idx],
                        x_ref_val[start:stop],
                        x_alt_val[start:stop],
                        theta_val[start:stop],
                    ).item()
                )
        val_loss = total / max(len(val_idx), 1)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"    [w-net epoch {epoch + 1}] val_loss={val_loss:.6f}")
        if stopper.step(val_loss, model, epoch):
            if verbose:
                print(
                    f"    early stopping at epoch {epoch + 1} "
                    f"(best={stopper.best_epoch + 1}, loss={stopper.best_loss:.6f})"
                )
            break
    stopper.restore(model)


@dataclass
class SingleBCEWFunction:
    nets: list
    nominal: float
    dim_z: int
    dim_x: int
    net_cfg: dict = field(default_factory=lambda: dict(DEFAULT_NET))
    subtract_reference: bool = True
    sim_prior: bool = False
    aggregate: str = "median"
    clip_max: float = 20.0
    clip_min: float = 0.0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    eval_batch_size: int = 100_000
    exp: Optional[Experiment] = None
    standardization: Optional[object] = None

    @torch.no_grad()
    def w_on(self, sample: Sample, m_alt: float) -> np.ndarray:
        """w(theta = m_alt) for every event of `sample`, combined over members."""
        z = _to_device(sample.z_phys, self.device).reshape(len(sample), -1)
        x = _to_device(sample.x_phys, self.device).reshape(len(sample), -1)
        bs = self.eval_batch_size
        per_member = []
        for net in self.nets:
            net.eval()
            chunks = []
            for start in range(0, len(z), bs):
                zb, xb = z[start : start + bs], x[start : start + bs]
                theta = torch.full(
                    (len(zb), 1), float(m_alt), dtype=torch.float32, device=self.device
                )
                chunks.append(net(zb, xb, theta).squeeze(-1).exp().cpu().numpy())
            per_member.append(np.concatenate(chunks))

        Ws = np.asarray(per_member)
        if self.aggregate == "median":
            w = np.median(Ws, axis=0)
        elif self.aggregate == "mean":
            w = np.mean(Ws, axis=0)
        else:
            raise ValueError(f"Unknown aggregate '{self.aggregate}'")
        w = np.nan_to_num(w, nan=1.0, posinf=self.clip_max, neginf=self.clip_min)
        return np.clip(w, self.clip_min, self.clip_max).astype(np.float64)

    def logw_torch(
        self, z: torch.Tensor, x: torch.Tensor, m_alt: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable log w in `m_alt`, for the theta gradient of Profile RAN and
        Profile AUSSIE.

        The members are combined by the mean of log w (the median is not
        smooth in theta), clipped like `w_on`, and not winsorized.
        """
        if not getattr(self, "_frozen", False):
            for net in self.nets:
                net.eval()
                for p in net.parameters():
                    p.requires_grad_(False)
            self._frozen = True
        zd = z.to(self.device, torch.float32).reshape(len(z), -1)
        xd = x.to(self.device, torch.float32)
        theta = m_alt.to(self.device, torch.float32).reshape(-1, 1)
        total = sum(net(zd, xd, theta) for net in self.nets)
        logw = (total / len(self.nets)).clamp(
            float(np.log(max(self.clip_min, 1e-8))), float(np.log(self.clip_max))
        )
        return logw.to(z.device, z.dtype)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "g": [net.state_dict() for net in self.nets],
                "meta": {
                    "kind": "single_bce",
                    "nominal": self.nominal,
                    "dim_z": self.dim_z,
                    "dim_x": self.dim_x,
                    "net": dict(self.net_cfg),
                    "subtract_reference": self.subtract_reference,
                    "sim_prior": self.sim_prior,
                    "aggregate": self.aggregate,
                    "clip_max": self.clip_max,
                    "clip_min": self.clip_min,
                    "standardization": self.standardization,
                },
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str,
        exp: Experiment,
        aggregate: Optional[str] = None,
        eval_batch_size: int = 100_000,
        device=torch.device("cpu"),
        clip_max: Optional[float] = None,
        clip_min: Optional[float] = None,
    ) -> "SingleBCEWFunction":
        payload = torch.load(path, map_location=device, weights_only=False)
        meta = payload["meta"]
        if meta.get("sim_prior", False) != exp.nuisance.sim_prior:
            raise ValueError(
                f"{path} was trained with sim_prior="
                f"{meta.get('sim_prior', False)}, the experiment has "
                f"{exp.nuisance.sim_prior}"
            )
        if clip_max is not None:
            meta["clip_max"] = float(clip_max)
        if clip_min is not None:
            meta["clip_min"] = float(clip_min)
        nets = []
        for state in payload["g"]:
            net = ResponseNetwork(
                meta["dim_z"],
                meta["dim_x"],
                meta["nominal"],
                meta["net"],
                subtract_reference=meta["subtract_reference"],
                standardization=meta["standardization"],
            ).to(device)
            net.load_state_dict(state)
            net.eval()
            nets.append(net)
        return cls(
            nets=nets,
            nominal=meta["nominal"],
            dim_z=meta["dim_z"],
            dim_x=meta["dim_x"],
            net_cfg=meta["net"],
            subtract_reference=meta["subtract_reference"],
            sim_prior=meta.get("sim_prior", False),
            aggregate=aggregate or meta["aggregate"],
            clip_max=meta["clip_max"],
            clip_min=meta["clip_min"],
            device=device,
            eval_batch_size=eval_batch_size,
            exp=exp,
            standardization=meta["standardization"],
        )


def train_single_w_function(
    exp: Experiment, cfg, device: torch.device, seed: int = 42, verbose: bool = True
) -> SingleBCEWFunction:
    """Train the ensemble of response classifiers on the Monte Carlo pool."""
    standardization = None
    if cfg.get("standardize", False):
        standardization = exp.standardization
        if standardization is None:
            raise ValueError(
                "wfunction.standardize needs experiment.standardize: "
                "true, which provides the fitted constants"
            )
    net_cfg = {**DEFAULT_NET, **dict(cfg.get("net", None) or {})}
    sim_prior = exp.nuisance.sim_prior
    subtract_reference = bool(cfg.get("subtract_reference", not sim_prior))
    if sim_prior and subtract_reference:
        raise ValueError(
            "wfunction.subtract_reference needs the Simulation at the "
            "nominal value, not nuisance.sim_prior"
        )
    nominal = float(exp.nuisance.nominal)
    dim_z, dim_x = exp.sim.dim_z, exp.sim.dim_x

    pool = np.arange(exp.n_events)
    z = _to_device(exp.truth(pool), device).reshape(len(pool), dim_z)
    x_nom = (
        None
        if sim_prior
        else _to_device(exp.simulate(pool, np.full(len(pool), nominal)), device)
    )
    n_val = int(round(float(cfg.get("val_frac", 0.5)) * len(pool)))

    nets = []
    for i in range(int(cfg.ensemble)):
        if verbose:
            print(f"\n  --- single w-network {i + 1}/{int(cfg.ensemble)} ---")
        rng = np.random.RandomState(seed + i)
        perm = rng.permutation(pool)  # split by event: both classes stay together
        net = ResponseNetwork(
            dim_z,
            dim_x,
            nominal,
            net_cfg,
            subtract_reference=subtract_reference,
            standardization=standardization,
        ).to(device)
        _fit(
            net,
            exp,
            z,
            x_nom,
            np.sort(perm[n_val:]),
            np.sort(perm[:n_val]),
            cfg,
            device,
            rng,
            verbose,
        )
        nets.append(net)

    wfunc = SingleBCEWFunction(
        nets=nets,
        nominal=nominal,
        dim_z=dim_z,
        dim_x=dim_x,
        net_cfg=net_cfg,
        subtract_reference=subtract_reference,
        sim_prior=sim_prior,
        aggregate=cfg.get("aggregate", "median"),
        clip_max=float(cfg.get("clip_max", 20.0)),
        clip_min=float(cfg.get("clip_min", 0.0)),
        device=device,
        eval_batch_size=int(cfg.get("eval_batch_size", 100_000)),
        exp=exp,
        standardization=standardization,
    )
    if verbose:
        print(diagnose(wfunc, exp))
    return wfunc


def diagnose(wfunc, exp: Experiment, thetas=(1.0, 1.3, 1.7, 2.0)) -> str:
    """w on the Simulation at a few theta values (the Simulation only)."""
    lines = ["  w-function diagnostics", "    theta   w_sim mean / p50 / p99"]
    for theta in thetas:
        w_sim = wfunc.w_on(exp.sim, theta)
        p50, p99 = np.percentile(w_sim, [50, 99])
        lines.append(f"    {theta:5.2f}   {w_sim.mean():6.3f} / {p50:6.3f} / {p99:7.3f}")
    return "\n".join(lines)
