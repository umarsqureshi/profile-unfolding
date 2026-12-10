"""OmniFold and Profile OmniFold.

Step 1 (pull) reweights the Simulation to the Data at detector level, step 2
(push) carries that reweighting back to particle level. In profiled mode both
steps include the response weight w(theta), and theta is updated once per
iteration by the M-step of theta.py on the method's own theta grid (`grid`:
`search_range` and `points`, uniformly spaced; default the experiment's grid),
from every start in `theta_init_list`, keeping the best goodness of fit.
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
from profile_unfolding.theta import ThetaProfiler
from profile_unfolding.training import TensorLoader, seed_everything, to_tensor, train_module


def _weighted_bce(module: nn.Module, batch) -> torch.Tensor:
    features, labels, weights = batch
    logits = module(features).squeeze(-1)
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (loss * weights).sum() / (weights.sum() + 1e-8)


class OmniFoldMethod(Method):
    def fit(self, ctx: RunContext) -> MethodResult:
        """One fit, or with `theta_init_list` (profiled) the multi-start recipe of
        the Profile OmniFold paper (arXiv:2512.07074, Sec. 4.1 and Eq. 13): a full
        fit from each starting theta, keeping the one whose final step-1
        classifier is closest to chance, i.e. the highest goodness of fit
        V = 1 - 2 |weighted validation accuracy - 0.5|. The selection uses the
        detector level only; every start's weights are kept in `variants`."""
        if not self.profile:
            return self._fit_once(ctx)
        table = self._table(ctx)
        starts = self.cfg.get("theta_init_list", None)
        if not starts:
            return self._fit_once(ctx, table.thetas[table.index_of(self.theta_init(ctx))], table)
        begin = time.time()
        fits = []
        for value in starts:
            theta0 = float(table.thetas[table.index_of(float(value))])
            ctx.log(f"    --- start theta0 = {theta0:.4f} (requested {float(value):g})")
            result = self._fit_once(ctx, theta0, table)
            acc = result.diagnostics["step1_val_acc"][-1]
            gof = 1.0 - 2.0 * abs(acc - 0.5)
            fits.append((theta0, result, gof))
            ctx.log(f"    start {theta0:.4f}: theta-hat {result.theta:.4f}, final step-1 "
                    f"accuracy {acc:.4f}, V {gof:.4f}")
        best = max(range(len(fits)), key=lambda i: fits[i][2])   # first of equals
        theta0, result, gof = fits[best]
        ctx.log(f"    selected start theta0 = {theta0:.4f} (V {gof:.4f}), "
                f"theta-hat {result.theta:.4f}")
        result.diagnostics["multistart"] = {
            "selected": best, "theta0": [f[0] for f in fits],
            "theta_hat": [f[1].theta for f in fits], "gof": [f[2] for f in fits],
            "theta_history": [f[1].theta_history for f in fits],
            "step1_val_acc": [f[1].diagnostics["step1_val_acc"] for f in fits]}
        result.variants = {f"theta0={f[0]:.4f}": {"logw": f[1].logw_truth, "theta": f[1].theta,
                                                  "theta0": f[0], "gof": f[2]} for f in fits}
        result.seconds = time.time() - begin
        return result

    def _table(self, ctx: RunContext):
        """w on this method's theta grid."""
        spec = self.cfg.get("grid", None)
        if not spec:
            return ctx.w_table(ctx.exp.nuisance.grid)
        lo, hi = (float(v) for v in spec["search_range"])
        return ctx.w_table(np.linspace(lo, hi, int(spec["points"])))

    def _fit_once(self, ctx: RunContext, theta0=None, table=None) -> MethodResult:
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

        theta = self.theta_init(ctx) if theta0 is None else float(theta0)
        theta_history = [theta] if self.profile else []
        step1_acc = []          # step-1 weighted validation accuracy per iteration
        if self.profile:
            profiler = ThetaProfiler(grid=table, sim_idx=exp.split_idx("sim", "fit"))
            w_resp = table.sim_at(theta).astype(np.float64)
        else:
            w_resp = np.ones(len(sim))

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
            if self.profile:
                step1_acc.append(self._weighted_accuracy(
                    clf_reco, pos=(x_dat, w_dat, dat_va),
                    neg=(x_sim, weights_push * w_resp * w_sim, sim_va), device=device))
            weights_pull = weights_push * self._dctr(clf_reco, x_sim, device, clip)

            self._fit_classifier(
                clf_truth, cfg.classifier,
                pos=(z_sim, weights_pull * w_resp * w_sim, sim_tr, sim_va),
                neg=(z_sim, w_sim, sim_tr, sim_va),
                device=device, desc=f"push{iteration + 1}", verbose=ctx.verbose)
            weights_push = self._dctr(clf_truth, z_sim, device, clip)

            if self.profile:
                # the M-step: the push step's target, pull weights x w(theta_n) x
                # sample weight, are the posterior weights
                theta, q = profiler.best(weights_pull * w_resp * w_sim)
                if ctx.verbose:
                    j = int(np.argmax(q))
                    lo, hi = max(j - 1, 0), min(j + 1, len(q) - 1)
                    print(f"      Q(theta): argmax {theta:.4f}, "
                          f"Q[{profiler.thetas[lo]:.3f}..{profiler.thetas[hi]:.3f}] = "
                          + " ".join(f"{v:+.6f}" for v in q[lo:hi + 1]))
                w_resp = table.sim_at(theta).astype(np.float64)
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
                         **({"step1_val_acc": step1_acc} if self.profile else {}),
                         **weight_summary(weights_push)},
        )

    @staticmethod
    @torch.no_grad()
    def _weighted_accuracy(module, pos, neg, device) -> float:
        """Weighted accuracy of a step-1 classifier on the validation events, with
        each class normalised to unit mean weight as in training (logit > 0 is
        classified as Data)."""
        module.eval()

        def correct(feats, idx, label):
            out = [(module(b).squeeze(-1) > 0).cpu().numpy()
                   for (b,) in TensorLoader([feats[idx]], 200_000, shuffle=False)]
            return (np.concatenate(out) == bool(label)).astype(np.float64)

        (f_pos, w_pos, va_pos), (f_neg, w_neg, va_neg) = pos, neg
        wp = w_pos[va_pos] / max(w_pos[va_pos].mean(), 1e-12)
        wn = w_neg[va_neg] / max(w_neg[va_neg].mean(), 1e-12)
        hits = np.dot(wp, correct(f_pos, va_pos, 1)) + np.dot(wn, correct(f_neg, va_neg, 0))
        return float(hits / (wp.sum() + wn.sum()))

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
