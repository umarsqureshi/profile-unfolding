"""AUSSIE and Profile AUSSIE (kernel unfolder, MLC loss).

A detector-level classifier gives lw_x = log p_data(x) / p_sim(x). The
particle-level network lw_z = log nu(z) is then trained so that the residual
1 - nu(z) w(theta) / r(x) has zero RKHS norm under a Gaussian kernel on the
detector features. Profiled, theta is either profiled on the shared grid
(`theta_mode: grid`) or trained jointly with nu by gradient descent through a
differentiable w (`theta_mode: gradient`).

`lambda_smooth` (off by default) adds RAN's finite-difference curvature
(`smooth_order` 2) or slope (1) penalty on log nu along z, with step
`smooth_step` in network-input units, to the training loss (not to the
validation loss).
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from profile_unfolding.methods.base import Method, MethodResult, RunContext
from profile_unfolding.methods.ran import _reco_binning, _Smoothness
from profile_unfolding.metrics import vlc_histograms, weight_summary
from profile_unfolding.nets import build_mlp, make_optimizer
from profile_unfolding.training import (
    EarlyStopper,
    TensorLoader,
    seed_everything,
    to_tensor,
    train_module,
)


def _classifier_bce(module: nn.Module, batch) -> torch.Tensor:
    features, labels, weights = batch
    logits = module(features).squeeze(-1)
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    w_pos = weights * labels
    w_neg = weights * (1 - labels)
    # each class is normalised separately, so the logit estimates log r
    loss_pos = (loss * w_pos).sum() / (w_pos.sum() + 1e-8)
    loss_neg = (loss * w_neg).sum() / (w_neg.sum() + 1e-8)
    return (loss_pos + loss_neg) / 2


def get_reco_classifier(ctx: RunContext, cfg, verbose: bool = True) -> nn.Module:
    """The Data/Simulation classifier of this run, trained once and shared by
    AUSSIE and Profile AUSSIE."""
    cache_key = ("aussie_reco_classifier", ctx.run_index)
    if cache_key in ctx.cache:
        return ctx.cache[cache_key]

    exp, device = ctx.exp, ctx.device
    sim, data = exp.sim, exp.data
    x_sim = to_tensor(sim.x, device)
    x_dat = to_tensor(data.x, device)

    def build(split):
        si = exp.split_idx("sim", split)
        di = exp.split_idx("data", split)
        features = torch.cat([x_dat[di], x_sim[si]], dim=0)
        labels = torch.cat(
            [torch.ones(len(di), device=device), torch.zeros(len(si), device=device)]
        )
        weights = torch.cat(
            [
                to_tensor(data.w[di] / max(data.w[di].mean(), 1e-12), device),
                to_tensor(sim.w[si] / max(sim.w[si].mean(), 1e-12), device),
            ]
        )
        tensors = [features, labels, weights]
        if split == "val":
            # the val loader does not shuffle, and the loss normalises each
            # class per batch: mix the classes, else each batch has one class
            # and its loss is half the BCE
            perm = np.random.RandomState(ctx.seed).permutation(len(labels))
            perm = torch.from_numpy(perm).to(device)
            tensors = [t[perm] for t in tensors]
        return tensors

    module = build_mlp(cfg, sim.dim_x, 1).to(device)
    if verbose:
        n_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"    training detector-level classifier ({n_params} parameters)")
    train_module(
        module,
        _classifier_bce,
        build("train"),
        build("val"),
        cfg=cfg,
        desc="cls",
        verbose=verbose,
    )
    module.eval()
    ctx.cache[cache_key] = module
    return module


def _clamp_logw(logw: torch.Tensor, clamp) -> torch.Tensor:
    """Cap a weight at `clamp` in log space."""
    if clamp is None:
        return logw
    return logw.clamp(max=float(np.log(float(clamp))))


class AussieMethod(Method):
    def fit(self, ctx: RunContext) -> MethodResult:
        cfg = self.cfg
        selection = cfg.get("selection", "val_loss")
        if selection not in ("val_loss", "reco_vlc"):
            raise ValueError("aussie.selection must be 'val_loss' or 'reco_vlc'")
        device = ctx.device
        exp = ctx.exp
        start = time.time()
        seed_everything(ctx.seed)

        classifier = get_reco_classifier(ctx, cfg.classifier, verbose=ctx.verbose)
        self._smooth = _Smoothness.from_config(cfg)
        self._wfunc = ctx.wfunc
        self._standardization = exp.standardization
        sim = exp.sim
        w_norm = sim.w / max(sim.w.mean(), 1e-12)
        tensors = {}
        for name in ("train", "val"):
            idx = exp.split_idx("sim", name)
            tensors[name] = {
                "z": to_tensor(sim.z[idx], device),
                "x": to_tensor(sim.x[idx], device),
                "w": to_tensor(w_norm[idx], device),
                "logw": torch.zeros(len(idx), device=device),
                "idx": idx,
            }

        theta = self.theta_init(ctx)
        theta_history = [theta] if self.profile else []
        theta_mode = cfg.get("theta_mode", "grid") if self.profile else "fixed"
        theta_param: Optional[nn.Parameter] = None
        if theta_mode == "gradient":
            theta_param = nn.Parameter(torch.tensor([float(theta)], device=device))
        elif theta_mode == "grid":
            self._set_response(ctx, tensors, theta, device)

        unfolder = build_mlp(cfg.unfolder, sim.dim_z, 1).to(device)
        optimizer = make_optimizer(unfolder.parameters(), cfg.optimizer)
        opt_theta = (
            make_optimizer([theta_param], cfg.optimizer_theta)
            if theta_param is not None
            else None
        )

        epochs = int(cfg.epochs)
        patience = cfg.get("patience", None)
        warmup = int(cfg.theta_warmup_epochs)
        update_every = int(cfg.theta_update_every)
        log_every = int(cfg.get("log_every", 0) or 0)
        keys = ("z", "x", "w", "logw")
        train_loader = TensorLoader(
            [tensors["train"][k] for k in keys],
            int(cfg.batch_size),
            shuffle=True,
            drop_last=True,
        )
        val_loader = TensorLoader(
            [tensors["val"][k] for k in keys], int(cfg.batch_size), shuffle=False
        )
        stopper = EarlyStopper(patience=int(patience) if patience else None)
        best_theta = theta     # theta at the stopper's best epoch, restored with nu

        for epoch in range(epochs):
            unfolder.train()
            losses = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                if opt_theta is not None:
                    opt_theta.zero_grad(set_to_none=True)
                loss = self._batch_loss(unfolder, classifier, batch, theta_param)
                loss.backward()
                optimizer.step()
                if opt_theta is not None:
                    opt_theta.step()
                    with torch.no_grad():
                        theta_param.clamp_(*exp.nuisance.search_range)
                losses.append(loss.detach())
            train_loss = float(torch.stack(losses).mean()) if losses else float("nan")

            unfolder.eval()
            with torch.no_grad():
                val_loss = float(
                    torch.stack(
                        [
                            self._batch_loss(
                                unfolder, classifier, batch, theta_param
                            ).detach()
                            for batch in val_loader
                        ]
                    ).mean()
                )

            if theta_param is not None:
                theta = float(theta_param.detach().cpu())
                theta_history.append(theta)

            reset = False
            if (
                theta_mode == "grid"
                and (epoch + 1) >= warmup
                and (epoch + 1) % update_every == 0
            ):
                reset = len(theta_history) == 1
                previous = theta
                theta = self.profile_theta(ctx)
                self._set_response(ctx, tensors, theta, device)
                theta_history.append(theta)
                if reset:
                    ctx.log(
                        f"    [epoch {epoch + 1}] first theta update -> "
                        f"{theta:.4f}; resetting model selection"
                    )
                elif ctx.verbose and previous != theta:
                    print(
                        f"    [epoch {epoch + 1}] theta {previous:.4f} -> {theta:.4f}"
                    )

            score = val_loss if selection == "val_loss" else self._reco_vlc(ctx, unfolder, theta)
            if reset:
                # the objective just changed: restart early stopping
                stopper = EarlyStopper(patience=stopper.patience)
                best_theta = theta
                stop = False
            else:
                stop = stopper.step(score, unfolder, epoch)
                if stopper.best_epoch == epoch:
                    best_theta = theta

            if (
                ctx.verbose
                and log_every
                and ((epoch + 1) % log_every == 0 or epoch == 0)
            ):
                msg = (
                    f"    [epoch {epoch + 1:4d}/{epochs}] "
                    f"train={train_loss:+.6f} val={val_loss:+.6f}"
                )
                if selection == "reco_vlc":
                    msg += f" reco_vlc={score:.6f}"
                print(msg + (f" theta={theta:.3f}" if self.profile else ""))
            if stop:
                ctx.log(
                    f"    early stop at epoch {epoch + 1} "
                    f"(best epoch {stopper.best_epoch + 1})"
                )
                break

        stopper.restore(unfolder)
        logw = self.predict_logw(unfolder, sim, device)
        logw = np.minimum(logw, np.log(float(cfg.weight_clamp)))
        logw = logw - np.log(max(float(np.exp(logw).mean()), 1e-12))
        return MethodResult(
            logw_truth=logw,
            theta=best_theta if self.profile else None,
            theta_history=theta_history,
            seconds=time.time() - start,
            diagnostics={
                "theta_mode": theta_mode,
                "selection": selection,
                "best_score": stopper.best_loss,
                "best_epoch": stopper.best_epoch + 1,
                **weight_summary(np.exp(logw)),
            },
        )

    def _reco_vlc(self, ctx: RunContext, unfolder: nn.Module, theta) -> float:
        """RAN's selection metric: VLC of the jointly binned detector features
        on the val split."""
        exp, cfg = ctx.exp, self.cfg
        idx = exp.split_idx("sim", "val")
        if getattr(self, "_reco_vlc_bins", None) is None:
            data_idx = exp.split_idx("data", "val")
            self._reco_vlc_bins = _reco_binning(
                exp.sim.x[idx], exp.data.x[data_idx], exp.data.w[data_idx],
                int(cfg.get("reco_val_bins", 20)))
        bin_sim, h_data = self._reco_vlc_bins
        logw = self.predict_logw(unfolder, exp.sim[idx], ctx.device).astype(np.float64)
        if cfg.get("weight_clamp") is not None:
            logw = np.minimum(logw, np.log(float(cfg.weight_clamp)))
        w = np.exp(logw)
        if self.profile:
            w = w * ctx.response_weights(theta)[idx]
            if cfg.get("effective_clamp") is not None:
                w = np.minimum(w, float(cfg.effective_clamp))
        h_sim = np.bincount(bin_sim, weights=w * exp.sim.w[idx], minlength=len(h_data))
        return vlc_histograms(h_data, h_sim / h_sim.sum())

    def _set_response(self, ctx, tensors, theta: float, device) -> None:
        logw_all = np.log(np.clip(ctx.response_weights(theta), 1e-12, None))
        for entry in tensors.values():
            entry["logw"].copy_(to_tensor(logw_all[entry["idx"]], device))

    def _batch_loss(self, unfolder, classifier, batch, theta_param) -> torch.Tensor:
        z, x, w, logw_resp = batch
        smooth = getattr(self, "_smooth", None) if torch.is_grad_enabled() else None
        if smooth is None:
            lw_raw, smooth_penalty = unfolder(z).squeeze(-1), None
        else:
            out = unfolder(smooth.shifted(z)).squeeze(-1)
            lw_raw, smooth_penalty = out[:len(z)], smooth.penalty(out, len(z))
        lw_z = _clamp_logw(lw_raw, self.cfg.weight_clamp)
        lw_total = lw_z
        if self.profile:
            if theta_param is not None:
                m_alt = theta_param.expand(len(z)).unsqueeze(-1)
                # the w-function takes physical units
                z_phys, x_phys = (
                    (z, x)
                    if self._standardization is None
                    else self._standardization.reverse(z, x)
                )
                lw_total = lw_z + self._wfunc.logw_torch(z_phys, x_phys, m_alt).squeeze(
                    -1
                )
            else:
                lw_total = lw_z + logw_resp
            lw_total = _clamp_logw(lw_total, self.cfg.get("effective_clamp"))
        penalty = self._weight_penalty(lw_z)
        classifier.eval()
        with torch.no_grad():
            lw_x = classifier(x).squeeze(-1)
        loss = self._kernel_loss(x, lw_total, lw_x, w) + penalty
        return loss if smooth_penalty is None else loss + smooth_penalty

    def _weight_penalty(self, lw_z: torch.Tensor) -> torch.Tensor:
        """Optional Bregman barrier lambda * mean(nu - log nu - 1) on nu(z)."""
        if not self.cfg.get("weight_regularizer", None):
            return torch.zeros((), device=lw_z.device, dtype=lw_z.dtype)
        if self.cfg.weight_regularizer != "bregman":
            raise ValueError("aussie.weight_regularizer must be 'bregman' or null")
        t = lw_z.exp() + 1e-6
        return float(self.cfg.lambda_barrier) * (t - t.log() - 1.0).mean()

    def _kernel_loss(self, x, lw_z, lw_x, w) -> torch.Tensor:
        """U-statistic r' K r / (n (n - 1)) of the MLC residual r = 1 - nu w / r_x."""
        residual = (1 - (lw_z - lw_x).exp()) * w
        dist = torch.cdist(x, x, p=float(self.cfg.get("kernel_p", 2.0)))
        scale = self._kernel_bandwidth(dist)
        kernel = torch.exp(-0.5 * dist.pow(2) / scale**2)
        kernel.diagonal().zero_()
        n = len(x)
        return residual @ kernel @ residual / (n * (n - 1))

    def _kernel_bandwidth(self, dist: torch.Tensor):
        """A fixed width, or `median`: the median pairwise distance of the batch."""
        spec = self.cfg.get("kernel_scale", "median")
        if not isinstance(spec, str):
            return float(spec)
        n = len(dist)
        off_diagonal = ~torch.eye(n, dtype=torch.bool, device=dist.device)
        return dist.detach()[off_diagonal].median().clamp_min(1e-6)
