"""RAN and Profile RAN: WGAN-GP reweighting of the Simulation.

The generator g(z) reweights particle-level Simulation events; the critic
compares the reweighted detector-level Simulation with the Data. Profile RAN
uses the effective weight g(z) w(z, x, theta) and profiles theta on the shared
grid. Each minibatch mixes Simulation and Data events from the training
splits. The checkpoint is selected without particle-level information, by the
detector-level VLC between the reweighted Simulation and the Data on the
validation split.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from profile_unfolding.methods.base import Method, MethodResult, RunContext
from profile_unfolding.metrics import vlc_histograms, weight_summary
from profile_unfolding.nets import RANCritic, RANGenerator, make_optimizer
from profile_unfolding.training import TensorLoader, seed_everything, to_tensor


class RANMethod(Method):
    def fit(self, ctx: RunContext) -> MethodResult:
        cfg = self.cfg
        device = ctx.device
        exp = ctx.exp
        start = time.time()
        seed_everything(ctx.seed)

        # Simulation rows first, then Data rows (whose z is unused)
        sim, data = exp.sim, exp.data
        n_mc, n_data = len(sim), len(data)
        y_reco_all = np.concatenate([sim.x, data.x], axis=0).astype(np.float32)
        z_all = np.concatenate([sim.z, np.zeros((n_data, sim.dim_z), dtype=np.float32)],
                               axis=0)
        labels_all = np.concatenate([np.zeros(n_mc, dtype=np.float32),
                                     np.ones(n_data, dtype=np.float32)])
        sample_w_all = np.concatenate([sim.w, data.w]).astype(np.float32)

        theta = self.theta_init(ctx)
        theta_history = [theta]
        w_full = (ctx.response_weights(theta).astype(np.float32) if self.profile
                  else np.ones(n_mc, dtype=np.float32))
        w_combined = np.ones(n_mc + n_data, dtype=np.float32)
        w_combined[:n_mc] = w_full

        oidx_tr = np.concatenate([exp.split_idx("sim", "train"),
                                  n_mc + exp.split_idx("data", "train")])
        sim_sel = exp.split_idx("sim", "val")
        data_sel = exp.split_idx("data", "val")
        z_tr, y_tr = z_all[oidx_tr], y_reco_all[oidx_tr]
        lab_tr, sw_tr = labels_all[oidx_tr], sample_w_all[oidx_tr]
        wr_tr = w_combined[oidx_tr]
        mc_mask_tr = lab_tr == 0
        z_sel = sim.z[sim_sel]
        sw_mc_sel = sim.w[sim_sel]

        batch_size = int(cfg.batch_size)
        clamp = float(cfg.weight_clamp)
        n_disc = int(cfg.n_critic)
        m_gen = int(cfg.n_generator)
        gp_lambda = float(cfg.gp_lambda)
        lambda_mean = float(cfg.lambda_mean)
        lambda_var = float(cfg.lambda_var)
        grad_clip = float(cfg.get("grad_clip", 1.0))
        eff_clamp = cfg.get("effective_clamp", None)
        eff_clamp = None if eff_clamp is None else float(eff_clamp)
        epochs = int(cfg.epochs)
        eval_every = int(cfg.eval_every)
        warmup = int(cfg.theta_warmup_epochs)
        update_every = int(cfg.theta_update_every)

        # spectral norm on the critic for RAN, off for Profile RAN, unless set
        use_sn = (bool(cfg.critic.spectral_norm)
                  if cfg.critic.get("spectral_norm", None) is not None
                  else not self.profile)
        generator = RANGenerator(
            sim.dim_z, width=int(cfg.generator.width), depth=int(cfg.generator.depth),
            dropout=float(cfg.generator.get("dropout", 0.0) or 0.0),
            norm=cfg.generator.get("norm", "batch"),
            output=cfg.generator.get("output", "log_softplus")).to(device)
        critic = RANCritic(
            sim.dim_x, width=int(cfg.critic.width), depth=int(cfg.critic.depth),
            dropout=float(cfg.critic.get("dropout", 0.0) or 0.0),
            spectral_norm=use_sn, clamp=float(cfg.critic.clamp),
            norm=cfg.critic.get("norm", "layer")).to(device)

        self._pretrain(generator, z_tr[mc_mask_tr], cfg, device)
        opt_gen = make_optimizer(generator.parameters(), cfg.optimizer_generator)
        opt_disc = make_optimizer(critic.parameters(), cfg.optimizer_critic)
        loader = self._make_loader(z_tr, y_tr, lab_tr, sw_tr, wr_tr, batch_size, device)
        sim_reco_bin, data_reco_hist = _reco_binning(
            sim.x[sim_sel], data.x[data_sel], data.w[data_sel],
            int(cfg.reco_val_bins))

        best = _empty_best(theta)
        history = []          # (epoch, detector-level val VLC, theta)
        for epoch in range(epochs):
            d_losses, g_losses = [], []
            for z_b, y_b, lab_b, sw_b, wr_b in loader:
                alt = lab_b.squeeze() == 0
                if int(alt.sum()) < 10:
                    continue

                for _ in range(n_disc):
                    generator.eval()
                    with torch.no_grad():
                        g = generator(z_b).squeeze(-1).clamp(0.0, clamp)
                        weff = (g * wr_b * sw_b) if self.profile else (g * sw_b)
                        if eff_clamp is not None:
                            weff = weff.clamp(0.0, eff_clamp)
                        # Data rows keep their sample weight; the Simulation
                        # rows are normalised to unit mean
                        weff = torch.where(lab_b.squeeze() == 1, sw_b, weff)
                        weff = weff / (weff[alt].mean() + 1e-8)
                        weff = torch.where(lab_b.squeeze() == 1, sw_b, weff)
                    critic.train()
                    opt_disc.zero_grad(set_to_none=True)
                    d_loss = self._critic_loss(critic, y_b, lab_b, weff, gp_lambda)
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)
                    opt_disc.step()
                    d_losses.append(d_loss.detach())

                for _ in range(m_gen):
                    generator.train()
                    opt_gen.zero_grad(set_to_none=True)
                    z_mc, y_mc, sw_mc = z_b[alt], y_b[alt], sw_b[alt]
                    g = generator(z_mc).squeeze(-1).clamp(0.0, clamp)
                    weff = (g * wr_b[alt] * sw_mc) if self.profile else (g * sw_mc)
                    if eff_clamp is not None:
                        weff = weff.clamp(0.0, eff_clamp)
                    critic.eval()
                    for p in critic.parameters():
                        p.requires_grad_(False)
                    scores = critic(y_mc).squeeze(-1)
                    for p in critic.parameters():
                        p.requires_grad_(True)
                    g_loss = self._generator_loss(scores, weff, lambda_mean, lambda_var)
                    g_loss.backward()
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                    opt_gen.step()
                    g_losses.append(g_loss.detach())

            if (self.profile and (epoch + 1) >= warmup
                    and (epoch + 1) % update_every == 0):
                first = len(theta_history) == 1
                new_theta = self.profile_theta(ctx)
                if new_theta != theta or first:
                    theta = new_theta
                    w_full = ctx.response_weights(theta).astype(np.float32)
                    w_combined[:n_mc] = w_full
                    wr_tr = w_combined[oidx_tr]
                    loader = self._make_loader(z_tr, y_tr, lab_tr, sw_tr, wr_tr,
                                               batch_size, device)
                theta_history.append(theta)
                if first:
                    # the objective has changed: restart selection and optimizers
                    ctx.log(f"    [epoch {epoch + 1}] first theta update -> "
                            f"{theta:.4f}; resetting selection + optimizers")
                    best = _empty_best(theta, epoch)
                    opt_gen = make_optimizer(generator.parameters(), cfg.optimizer_generator)
                    opt_disc = make_optimizer(critic.parameters(), cfg.optimizer_critic)
                elif theta_history[-2] != theta:
                    ctx.log(f"    [epoch {epoch + 1}] theta "
                            f"{theta_history[-2]:.4f} -> {theta:.4f}")

            if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
                g_sel = self._predict_weights(generator, z_sel, clamp, device)
                if not _weights_sane(g_sel):
                    if ctx.verbose and (epoch + 1) % (eval_every * 10) == 0:
                        print(f"    [epoch {epoch + 1:4d}/{epochs}] skipping "
                              f"checkpoint (weight mean={g_sel.mean():.3g})")
                    continue
                w_reco = g_sel * sw_mc_sel
                if self.profile:
                    w_reco = w_reco * w_full[sim_sel]
                if eff_clamp is not None:
                    w_reco = np.clip(w_reco, 0.0, eff_clamp)
                h_sim = np.bincount(sim_reco_bin, weights=w_reco,
                                    minlength=len(data_reco_hist))
                reco_vlc = vlc_histograms(data_reco_hist, h_sim / h_sim.sum())
                history.append([epoch + 1, reco_vlc, theta])
                if reco_vlc < best["score"]:
                    best = {"score": reco_vlc, "theta": theta, "epoch": epoch,
                            "state": {k: v.detach().clone()
                                      for k, v in generator.state_dict().items()}}
                if ctx.verbose and (epoch + 1) % (eval_every * 10) == 0:
                    d = float(torch.stack(d_losses).mean()) if d_losses else float("nan")
                    g = float(torch.stack(g_losses).mean()) if g_losses else float("nan")
                    msg = (f"    [epoch {epoch + 1:4d}/{epochs}] D={d:+.4f} G={g:+.4f} "
                           f"reco_vlc={reco_vlc:.5f} <g>={g_sel.mean():.3f}")
                    print(msg + (f" theta={theta:.3f}" if self.profile else ""))

        if best["state"] is not None:
            generator.load_state_dict(best["state"])
            theta = best["theta"]

        weights = self._predict_weights(generator, sim.z, clamp, device)
        logw = np.log(np.clip(weights, 1e-12, None))
        weights = np.exp(logw)
        if not _weights_sane(weights):
            ctx.log(f"    WARNING: final generator looks collapsed "
                    f"(mean={weights.mean():.3g})")
        return MethodResult(
            logw_truth=logw,
            theta=theta if self.profile else None,
            theta_history=theta_history if self.profile else [],
            seconds=time.time() - start,
            diagnostics={"best_val_reco_vlc": best["score"],
                         "best_epoch": best["epoch"] + 1,
                         "val_history": history,
                         "spectral_norm": use_sn,
                         **weight_summary(weights)},
        )

    @staticmethod
    def _make_loader(z, y, lab, sw, wr, batch_size, device):
        return TensorLoader(
            [to_tensor(z, device), to_tensor(y, device),
             to_tensor(lab.reshape(-1, 1), device), to_tensor(sw, device),
             to_tensor(wr, device)],
            batch_size, shuffle=True, drop_last=True)

    @staticmethod
    def _pretrain(generator, z_mc, cfg, device) -> None:
        """Fit g(z) = 1 before the adversarial game."""
        steps = int(cfg.pretrain_steps)
        if steps <= 0 or len(z_mc) == 0:
            return
        z_mc = to_tensor(z_mc, device)
        opt = torch.optim.Adam(generator.parameters(), lr=float(cfg.pretrain_lr))
        n_sub = min(4096, len(z_mc))
        generator.train()
        for _ in range(steps):
            idx = torch.randperm(len(z_mc), device=device)[:n_sub]
            opt.zero_grad(set_to_none=True)
            ((generator(z_mc[idx]) - 1.0) ** 2).mean().backward()
            opt.step()

    @torch.no_grad()
    def _predict_weights(self, generator, z, clamp, device) -> np.ndarray:
        generator.eval()
        z_t = to_tensor(np.asarray(z, dtype=np.float32), device)
        out = []
        for start in range(0, len(z_t), 200_000):
            g = generator(z_t[start:start + 200_000]).squeeze(-1).clamp(0.0, clamp)
            out.append(g.cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    @staticmethod
    def _critic_loss(critic, y_reco, labels, weights, gp_lambda: float):
        """Weighted mean score of the Simulation minus that of the Data, plus GP."""
        scores = critic(y_reco).squeeze(-1)
        truth = labels.squeeze() == 1
        alt = ~truth
        loss = ((weights[alt] * scores[alt]).sum() / (weights[alt].sum() + 1e-8)
                - (weights[truth] * scores[truth]).sum() / (weights[truth].sum() + 1e-8))
        return loss + gp_lambda * _gradient_penalty(critic, y_reco[truth], y_reco[alt])

    @staticmethod
    def _generator_loss(scores, weff, lambda_mean: float, lambda_var: float):
        """WGAN generator loss on weights normalised by their detached batch
        mean, plus (mean - 1)^2 and variance penalties on the weights."""
        adv = -(weff / (weff.mean().detach() + 1e-8) * scores).mean()
        penalty = lambda_mean * (weff.mean() - 1.0) ** 2 + lambda_var * weff.var()
        return adv + penalty


def _empty_best(theta: float, epoch: int = -1) -> dict:
    return {"score": float("inf"), "state": None, "theta": theta, "epoch": epoch}


def _reco_binning(x_sim, x_data, w_data, n_bins: int):
    """Joint quantile binning of the detector-level features of the validation
    split. Returns the flat bin of every Simulation event and the normalised
    Data histogram."""
    bin_sim = np.zeros(len(x_sim), dtype=np.int64)
    bin_data = np.zeros(len(x_data), dtype=np.int64)
    n_total = 1
    for j in range(x_sim.shape[1]):
        pooled = np.concatenate([x_sim[:, j], x_data[:, j]])
        cuts = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        n_j = len(cuts) + 1
        bin_sim = bin_sim * n_j + np.searchsorted(cuts, x_sim[:, j], side="right")
        bin_data = bin_data * n_j + np.searchsorted(cuts, x_data[:, j], side="right")
        n_total *= n_j
    h_data = np.bincount(bin_data, weights=w_data, minlength=n_total)
    return bin_sim, h_data / h_data.sum()


def _gradient_penalty(critic, x_real, x_fake) -> torch.Tensor:
    n = min(len(x_real), len(x_fake))
    x_real, x_fake = x_real[:n], x_fake[:n]
    alpha = torch.rand(n, 1, device=x_real.device)
    x_interp = (alpha * x_real + (1 - alpha) * x_fake).requires_grad_(True)
    scores = critic(x_interp)
    grads = torch.autograd.grad(outputs=scores, inputs=x_interp,
                                grad_outputs=torch.ones_like(scores),
                                create_graph=True, retain_graph=True)[0]
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()


def _weights_sane(weights: np.ndarray, mean_lo: float = 0.1, mean_hi: float = 10.0) -> bool:
    """Reject a collapsed generator before it can be selected."""
    mean = float(np.mean(weights))
    return np.isfinite(mean) and mean_lo <= mean <= mean_hi and float(np.std(weights)) > 0.0
