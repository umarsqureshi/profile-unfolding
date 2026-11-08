"""OmniFold and Profile OmniFold.

Step 1 (pull) reweights the Simulation to the Data at detector level, step 2
(push) carries that reweighting back to particle level. In profiled mode both
steps include the response weight w(theta), and theta is profiled once per
iteration.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from profile_unfolding.methods.base import Method, MethodResult, RunContext
from profile_unfolding.metrics import weight_summary
from profile_unfolding.nets import build_mlp
from profile_unfolding.training import TensorLoader, seed_everything, to_tensor, train_module


def _weighted_bce(module: nn.Module, batch) -> torch.Tensor:
    features, labels, weights = batch
    logits = module(features).squeeze(-1)
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (loss * weights).sum() / (weights.sum() + 1e-8)


class OmniFoldMethod(Method):
    def fit(self, ctx: RunContext) -> MethodResult:
        cfg = self.cfg
        device = ctx.device
        exp = ctx.exp
        start = time.time()
        seed_everything(ctx.seed)

        sim, data = exp.sim, exp.data
        sim_tr = exp.split_idx("sim", "train")
        sim_va = exp.split_idx("sim", "val")
        dat_tr = exp.split_idx("data", "train")
        dat_va = exp.split_idx("data", "val")
        z_sim = to_tensor(sim.z, device)
        x_sim = to_tensor(sim.x, device)
        w_sim = np.asarray(sim.w, dtype=np.float64)
        x_dat = to_tensor(data.x, device)
        w_dat = np.asarray(data.w, dtype=np.float64)

        theta = self.theta_init(ctx)
        theta_history = [theta] if self.profile else []
        w_resp = ctx.response_weights(theta) if self.profile else np.ones(len(sim))

        clip = float(cfg.weight_clip)
        n_iter = int(cfg.iterations)
        # both classifiers are warm-started across iterations
        clf_reco = build_mlp(cfg.classifier, sim.dim_x, 1).to(device)
        clf_truth = build_mlp(cfg.classifier, sim.dim_z, 1).to(device)
        weights_push = np.ones(len(sim), dtype=np.float64)
        weights_pull = np.ones(len(sim), dtype=np.float64)

        for iteration in range(n_iter):
            if ctx.verbose:
                msg = f"    iteration {iteration + 1}/{n_iter}"
                print(msg + (f" (theta={theta:.4f})" if self.profile else ""))

            self._fit_classifier(
                clf_reco, cfg.classifier,
                pos=(x_dat, w_dat, dat_tr, dat_va),
                neg=(x_sim, weights_push * w_resp * w_sim, sim_tr, sim_va),
                device=device, desc=f"pull{iteration + 1}", verbose=ctx.verbose)
            weights_pull = weights_push * self._dctr(clf_reco, x_sim, device, clip)

            self._fit_classifier(
                clf_truth, cfg.classifier,
                pos=(z_sim, weights_pull * w_resp * w_sim, sim_tr, sim_va),
                neg=(z_sim, w_sim, sim_tr, sim_va),
                device=device, desc=f"push{iteration + 1}", verbose=ctx.verbose)
            weights_push = self._dctr(clf_truth, z_sim, device, clip)

            if self.profile:
                theta = self.profile_theta(ctx)
                w_resp = ctx.response_weights(theta)
                theta_history.append(theta)
                if ctx.verbose:
                    print(f"      theta -> {theta:.4f} "
                          f"(w mean={w_resp.mean():.3f} std={w_resp.std():.3f})")

        return MethodResult(
            logw_truth=np.log(np.clip(weights_push, 1e-12, None)),
            theta=theta if self.profile else None,
            theta_history=theta_history,
            seconds=time.time() - start,
            diagnostics={"iterations": n_iter,
                         "pull_weight_mean": float(weights_pull.mean()),
                         **weight_summary(weights_push)},
        )

    @staticmethod
    def _fit_classifier(module, cfg, pos, neg, device, desc, verbose):
        """Train a classifier between two weighted populations, each
        normalised to unit mean weight."""
        feats_pos, w_pos, tr_pos, va_pos = pos
        feats_neg, w_neg, tr_neg, va_neg = neg

        def build(idx_pos, idx_neg):
            features = torch.cat([feats_pos[idx_pos], feats_neg[idx_neg]], dim=0)
            labels = torch.cat([torch.ones(len(idx_pos), device=device),
                                torch.zeros(len(idx_neg), device=device)])
            weights = torch.cat([
                to_tensor(w_pos[idx_pos], device) / max(w_pos[idx_pos].mean(), 1e-12),
                to_tensor(w_neg[idx_neg], device) / max(w_neg[idx_neg].mean(), 1e-12)])
            return [features, labels, weights]

        return train_module(module, _weighted_bce,
                            train_tensors=build(tr_pos, tr_neg),
                            val_tensors=build(va_pos, va_neg),
                            cfg=cfg, desc=desc, verbose=verbose)

    @staticmethod
    @torch.no_grad()
    def _dctr(module, features, device, clip: float) -> np.ndarray:
        """Density ratio exp(logit), clipped to [0, clip]."""
        module.eval()
        chunks = [module(batch).squeeze(-1).exp().cpu().numpy()
                  for (batch,) in TensorLoader([features], 200_000, shuffle=False)]
        weights = np.nan_to_num(np.concatenate(chunks).astype(np.float64),
                                nan=1.0, posinf=clip, neginf=0.0)
        return np.clip(weights, 0.0, clip)
