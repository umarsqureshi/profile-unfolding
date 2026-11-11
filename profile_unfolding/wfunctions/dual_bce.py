"""Learned response ratio for the CMS experiment: w = w_RT / w_T.

Each ensemble member is a pair of BCE classifiers separating a nominal class
(importance-resampled truth, reco at the nominal m) from a systematic class
(unresampled truth, reco at m ~ U(train_range)), both labelled with an
independent random m:

    w_RT: [reco (2), truth (1), theta] -> f / (1 - f)
    w_T : [truth (1), theta]            -> f / (1 - f)

so that w_RT / w_T = p(x | z, theta) / p(x | z, nominal). Members are combined
by the median. Inputs are raw physical units (TeV).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from profile_unfolding.data import Experiment, Sample


class WRTNetwork(nn.Module):
    """3 x 50 ReLU + batch norm (dropout 0.1 after the second layer), sigmoid output."""

    def __init__(self, n_inputs=4, nodes=None, activation=None, sigmoid=True,
                 dropouts=None, standardization: Optional[object] = None):
        super().__init__()
        self.standardization = standardization
        nodes = [50, 50, 50] if nodes is None else nodes
        activation = nn.ReLU() if activation is None else activation
        dropouts = [0, 0.1, 0, 0] if dropouts is None else dropouts
        self.sigmoid = sigmoid
        self.n_inputs = n_inputs

        layers = nn.Sequential()
        for i in range(len(nodes) + 1):
            in_dim = n_inputs if i == 0 else nodes[i - 1]
            out_dim = nodes[i] if i < len(nodes) else 1
            layers.add_module(f"linear_{i}", nn.Linear(in_dim, out_dim))
            if i < len(nodes):
                layers.add_module(f"activation_{i}", activation)
                layers.add_module(f"batchnorm_{i}", nn.BatchNorm1d(out_dim))
            if i < len(dropouts) and dropouts[i] > 0:
                layers.add_module(f"dropout_{i}", nn.Dropout(p=dropouts[i]))
        if sigmoid:
            layers.add_module("sigmoid", nn.Sigmoid())
        self.layers = layers

    def inputs(self, T, R, theta):
        return torch.cat([R, T, theta], dim=1)

    def forward(self, T, R, theta):
        if self.standardization is not None:
            T, R = self.standardization.forward(T, R)
        out = self.layers(self.inputs(T, R, theta))
        if self.sigmoid:
            return out / (1 - out + 1e-14)
        return torch.exp(out)


class WTNetwork(WRTNetwork):
    def __init__(self, n_inputs=2, **kwargs):
        super().__init__(n_inputs=n_inputs, **kwargs)

    def inputs(self, T, R, theta):
        return torch.cat([T, theta], dim=1)


def _fit(model, train_loader, val_loader, lr, max_epoch, patience, device, verbose):
    """BCE on f = W / (W + 1) with early stopping; restores the best epoch."""
    loss_fn = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val, best_epoch, wait = None, None, 0
    for epoch in range(1, max_epoch + 1):
        model.train()
        for T, R, theta, label in train_loader:
            W = model(T.to(device), R.to(device), theta.to(device))
            loss = loss_fn(W / (W + 1), label.to(device).double())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss, n_batches = 0.0, 0
        with torch.no_grad():
            for T, R, theta, label in val_loader:
                W = model(T.to(device), R.to(device), theta.to(device))
                val_loss += loss_fn(W / (W + 1), label.to(device).double()).item()
                n_batches += 1
        val_loss /= max(n_batches, 1)
        if verbose and epoch % 10 == 0:
            print(f"    [w-net epoch {epoch}] val_loss={val_loss:.6f}")

        if best_val is None or val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"    early stopping at epoch {epoch} "
                          f"(best={best_epoch}, loss={best_val:.6f})")
                break
    model.load_state_dict(best_state)
    return model


class _TensorBatches:
    """The batches of DataLoader(Subset(TensorDataset(*tensors), indices)),
    gathered from device tensors. Like DataLoader with num_workers=0, every
    iterator draws one int64 from the torch RNG as its worker base seed and,
    when shuffling, one more to seed the permutation."""

    def __init__(self, tensors, indices, batch_size, shuffle, device):
        self.tensors = [t.to(device) for t in tensors]
        self.indices = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.device = device

    def __len__(self):
        return -(-len(self.indices) // self.batch_size)

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_()
        order = self.indices
        if self.shuffle:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
            order = order[torch.randperm(len(order), generator=generator)]
        order = order.to(self.device)
        for start in range(0, len(order), self.batch_size):
            rows = order[start:start + self.batch_size]
            yield tuple(t[rows] for t in self.tensors)


def _pairs(exp: Experiment, idx: np.ndarray):
    """Leading/subleading gen and nominal-reco pT of the experiment's dijet pairs."""
    gen, rec = exp.pair(np.asarray(idx))
    return (gen[:, 0].astype(np.float64), gen[:, 1].astype(np.float64),
            rec[:, 0].astype(np.float64), rec[:, 1].astype(np.float64))


def _reco_signed(lead_gen, sub_gen, lead_sim, sub_sim, m):
    """[sum, signed difference] of the reco pT at response m."""
    lead = lead_gen + m * (lead_sim - lead_gen)
    sub = sub_gen + m * (sub_sim - sub_gen)
    return np.column_stack([lead + sub, lead - sub]).astype(np.float64)


@dataclass
class DualBCEWFunction:
    wRT_list: list
    wT_list: list
    nominal: float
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
        T_np = np.asarray(sample.z_phys, dtype=np.float64).reshape(len(sample), -1)
        lg, sg, ls, ss = _pairs(self.exp, sample.idx)
        m_sample = np.asarray(sample.m, dtype=np.float64).reshape(-1)
        R_np = np.empty((len(sample), 2), dtype=np.float64)
        for value in np.unique(m_sample):
            rows = m_sample == value
            R_np[rows] = _reco_signed(lg[rows], sg[rows], ls[rows], ss[rows], value)
        T = torch.from_numpy(T_np).to(self.device)
        R = torch.from_numpy(R_np).to(self.device)

        per_member = []
        bs = self.eval_batch_size
        for wRT, wT in zip(self.wRT_list, self.wT_list):
            wRT.eval()
            wT.eval()
            chunks = []
            for start in range(0, len(T), bs):
                Tb, Rb = T[start:start + bs], R[start:start + bs]
                th = torch.full((len(Tb), 1), float(m_alt), dtype=torch.float64,
                                device=self.device)
                chunks.append((wRT(Tb, Rb, th) / (wT(Tb, Rb, th) + 1e-14))
                              .squeeze(-1).cpu().numpy())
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

    def logw_torch(self, z: torch.Tensor, x: torch.Tensor,
                   m_alt: torch.Tensor) -> torch.Tensor:
        """Differentiable log w in `m_alt`, for AUSSIE's `theta_mode: gradient`.

        The members are combined by the mean of log w (the median is not
        smooth in theta), clipped like `w_on`, and not winsorized.
        """
        if not getattr(self, "_frozen", False):
            for net in (*self.wRT_list, *self.wT_list):
                net.eval()
                for p in net.parameters():
                    p.requires_grad_(False)
            self._frozen = True
        T = z.to(self.device, torch.float64).reshape(len(z), -1)
        R = x.to(self.device, torch.float64)
        th = m_alt.to(self.device, torch.float64).reshape(-1, 1)
        total = 0.0
        for wRT, wT in zip(self.wRT_list, self.wT_list):
            total = total + (torch.log(wRT(T, R, th).clamp_min(1e-14))
                             - torch.log(wT(T, R, th) + 1e-14))
        logw = (total / len(self.wRT_list)).clamp(
            float(np.log(max(self.clip_min, 1e-8))), float(np.log(self.clip_max)))
        return logw.to(z.device, z.dtype)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "wRT": [n.state_dict() for n in self.wRT_list],
            "wT": [n.state_dict() for n in self.wT_list],
            "meta": {"nominal": self.nominal, "aggregate": self.aggregate,
                     "clip_max": self.clip_max, "clip_min": self.clip_min,
                     "standardization": self.standardization},
        }, path)

    @classmethod
    def load(cls, path: str, exp: Experiment, aggregate: Optional[str] = None,
             eval_batch_size: int = 100_000,
             device=torch.device("cpu")) -> "DualBCEWFunction":
        payload = torch.load(path, map_location=device, weights_only=False)
        meta = payload["meta"]
        standardization = meta.get("standardization")
        nets = []
        for key, net_cls, n_inputs in (("wRT", WRTNetwork, 4), ("wT", WTNetwork, 2)):
            members = []
            for state in payload[key]:
                net = net_cls(n_inputs=n_inputs,
                              standardization=standardization).double().to(device)
                net.load_state_dict(state)
                net.eval()
                members.append(net)
            nets.append(members)
        return cls(wRT_list=nets[0], wT_list=nets[1], nominal=meta["nominal"],
                   aggregate=aggregate or meta["aggregate"],
                   clip_max=meta["clip_max"], clip_min=meta["clip_min"],
                   device=device, eval_batch_size=eval_batch_size, exp=exp,
                   standardization=standardization)


def train_dual_w_function(exp: Experiment, cfg, device: torch.device,
                          seed: int = 42, verbose: bool = True) -> DualBCEWFunction:
    """Train the ensemble of (w_RT, w_T) pairs on the Monte Carlo pool."""
    from torch.utils.data import TensorDataset, random_split

    n_ensemble = int(cfg.ensemble)
    batch_size = int(cfg.batch_size)
    lr = float(cfg.optimizer.lr)
    patience = int(cfg.patience)
    max_epoch = int(cfg.epochs)
    lo, hi = exp.nuisance.train_range
    m_ref = float(exp.nuisance.nominal)
    standardization = None
    if cfg.get("standardize", False):
        standardization = exp.standardization
        if standardization is None:
            raise ValueError("wfunction.standardize needs experiment.standardize: "
                             "true, which provides the fitted constants")

    pool = np.arange(exp.n_events)
    lead_gen, sub_gen, lead_sim, sub_sim = _pairs(exp, pool)
    x_all = lead_gen + sub_gen
    weights_is = x_all * np.exp(x_all)
    weights_is = weights_is / weights_is.sum()
    N = len(x_all)

    rng = np.random.RandomState(seed)
    wRT_list, wT_list = [], []
    for i in range(n_ensemble):
        if verbose:
            print(f"\n  --- dual w-network {i + 1}/{n_ensemble} ---")
        idx = rng.choice(N, size=N, replace=True, p=weights_is)
        x_nom = (lead_gen[idx] + sub_gen[idx]).reshape(-1, 1)
        if m_ref == 1.0:
            y_nom = np.column_stack([lead_sim[idx] + sub_sim[idx],
                                     lead_sim[idx] - sub_sim[idx]])
        else:
            y_nom = _reco_signed(lead_gen[idx], sub_gen[idx], lead_sim[idx],
                                 sub_sim[idx], m_ref)
        theta_nom = rng.uniform(lo, hi, N).reshape(-1, 1)
        theta_sys = rng.uniform(lo, hi, N).reshape(-1, 1)
        y_sys = _reco_signed(lead_gen, sub_gen, lead_sim, sub_sim, theta_sys[:, 0])
        x_sys = x_all.reshape(-1, 1)

        tensors = [torch.from_numpy(np.concatenate([x_nom, x_sys]).astype(np.float64)),
                   torch.from_numpy(np.concatenate([y_nom, y_sys]).astype(np.float64)),
                   torch.from_numpy(np.concatenate([theta_nom, theta_sys]).astype(np.float64)),
                   torch.from_numpy(np.concatenate([np.zeros((N, 1)), np.ones((N, 1))])
                                    .astype(np.float64))]
        ds = TensorDataset(*tensors)
        n_train = len(ds) // 2
        ds_train, ds_val = random_split(ds, [n_train, len(ds) - n_train],
                                        generator=torch.Generator().manual_seed(seed + i))
        train_loader = _TensorBatches(tensors, ds_train.indices, batch_size,
                                      shuffle=True, device=device)
        val_loader = _TensorBatches(tensors, ds_val.indices, batch_size,
                                    shuffle=False, device=device)

        wRT = _fit(WRTNetwork(n_inputs=4, standardization=standardization).double().to(device),
                   train_loader, val_loader, lr, max_epoch, patience, device, verbose)
        wT = _fit(WTNetwork(n_inputs=2, standardization=standardization).double().to(device),
                  train_loader, val_loader, lr, max_epoch, patience, device, verbose)
        wRT_list.append(wRT)
        wT_list.append(wT)

    wfunc = DualBCEWFunction(
        wRT_list=wRT_list, wT_list=wT_list, nominal=exp.nuisance.nominal,
        aggregate=cfg.get("aggregate", "median"),
        clip_max=float(cfg.get("clip_max", 20.0)),
        clip_min=float(cfg.get("clip_min", 0.0)),
        device=device, eval_batch_size=int(cfg.get("eval_batch_size", 100_000)),
        exp=exp, standardization=standardization)
    if verbose:
        print(diagnose(wfunc, exp))
    return wfunc


def diagnose(wfunc, exp: Experiment, thetas=(0.5, 1.0, 1.3, 1.7, 2.0)) -> str:
    lines = ["  w-function diagnostics",
             "    theta   w_sim(mean/p50/p99)        E_data[log w]"]
    for theta in thetas:
        w_sim = wfunc.w_on(exp.sim, theta)
        w_dat = wfunc.w_on(exp.data, theta)
        p50, p99 = np.percentile(w_sim, [50, 99])
        elogw = float(np.average(np.log(np.clip(w_dat, 1e-12, None)),
                                 weights=exp.data.w))
        lines.append(f"    {theta:5.2f}   {w_sim.mean():6.3f} / {p50:6.3f} / "
                     f"{p99:7.3f}      {elogw:+.4f}")
    return "\n".join(lines)
