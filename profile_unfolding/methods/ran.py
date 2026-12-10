"""RAN and Profile RAN: adversarial reweighting of the Simulation.

The generator g(z) reweights particle-level Simulation events; a WGAN-GP critic
compares the reweighted detector-level Simulation with the Data, and the
generator loss adds a (mean - 1)^2 and a variance penalty on the weights. Each
minibatch mixes Simulation and Data events from the training splits. The
checkpoint is selected without particle-level information, by the
detector-level VLC between the reweighted Simulation and the Data on the
validation split.

Profile RAN uses the effective weight g(z) w(z, x, theta). theta is a
parameter trained with the generator (`optimizer_theta`) through the
adversarial term only, through the differentiable w; the weight penalties see w
detached. After `theta_warmup_epochs` at the initial value it is trained for
`theta_freeze_epochs` epochs (the search phase), then fixed at the average of
its values over the steps of the search phase after the first
`theta_average_skip_epochs` epochs. w is then evaluated at this value for every
Simulation event, and the remaining epochs train the generator and the critic
with these fixed weights. The checkpoint selection and the moving averages
start at the freeze, and theta-hat is the fixed value.

Options of the generator:
  ema_half_lives   exponential moving averages of the generator (half-lives
                   in generator updates), scored as selection candidates
  snapshot_window  the average of the last k raw snapshots' normalised
                   weights, scored as a selection candidate
  lambda_smooth    lambda * mean(D^2), D the finite-difference slope
                   (smooth_order 1) or curvature (2) of log g along z, with
                   step smooth_step in network-input units
  differentiable_norm
                   normalise the generator's weights by their batch mean
                   without detaching it, so the adversarial term cannot move
                   the overall weight scale (only the penalties set it)
"""

from __future__ import annotations

import copy
import time
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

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
        # the response weights of the Simulation rows: 1 unprofiled; profiled, w at
        # the live theta during the search phase (set per minibatch), then the
        # fixed table at the frozen theta
        w_full = np.ones(n_mc, dtype=np.float32)
        w_combined = np.ones(n_mc + n_data, dtype=np.float32)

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
        clamp = _optional_float(cfg.get("weight_clamp", None))
        n_disc = int(cfg.n_critic)
        m_gen = int(cfg.n_generator)
        gp_lambda = float(cfg.get("gp_lambda", 10.0))
        lambda_mean = float(cfg.lambda_mean)
        lambda_var = float(cfg.lambda_var)
        grad_clip = _optional_float(cfg.get("grad_clip", 1.0))
        eff_clamp = _optional_float(cfg.get("effective_clamp", None))
        epochs = int(cfg.epochs)
        eval_every = int(cfg.eval_every)
        smooth = _Smoothness.from_config(cfg)
        ema_half_lives = [float(h) for h in (cfg.get("ema_half_lives", None) or [])]
        snapshot_window = int(cfg.get("snapshot_window", 0) or 0)
        differentiable_norm = bool(cfg.get("differentiable_norm", False))

        theta_param = opt_theta = None
        theta_frozen = not self.profile    # unprofiled: theta is the nominal value
        if self.profile:
            warmup = int(cfg.get("theta_warmup_epochs", 0) or 0)
            freeze_epochs = int(cfg.get("theta_freeze_epochs", 0) or 0)
            avg_skip = int(cfg.get("theta_average_skip_epochs", 1))
            if freeze_epochs <= 0 or warmup + freeze_epochs >= epochs:
                raise ValueError("profile_ran needs 0 < theta_freeze_epochs < epochs - "
                                 f"theta_warmup_epochs, got {freeze_epochs} with "
                                 f"{epochs} epochs and {warmup} warm-up epochs")
            theta_param = torch.nn.Parameter(torch.tensor([float(theta)], device=device))
            opt_theta = make_optimizer([theta_param], cfg.get("optimizer_theta",
                                                              {"name": "adam", "lr": 1.0e-3}))
            lo, hi = exp.nuisance.search_range
            stdz = exp.standardization

            def logw_live(z_b, y_b, theta_t):
                """log w(z, x, theta) on standardized network inputs."""
                z_p, x_p = (z_b, y_b) if stdz is None else stdz.reverse(z_b, y_b)
                m_alt = theta_t.expand(len(z_b)).unsqueeze(-1)     # (n, 1)
                return ctx.wfunc.logw_torch(z_p, x_p, m_alt).reshape(-1)

        theta_sum = theta_count = None                 # step average for the freeze
        theta_diag = {"grad_rms": []}

        # spectral norm on the critic for RAN, off for Profile RAN, unless set
        use_sn = (bool(cfg.critic.spectral_norm)
                  if cfg.critic.get("spectral_norm", None) is not None
                  else not self.profile)
        generator = RANGenerator(
            sim.dim_z, width=int(cfg.generator.width), depth=int(cfg.generator.depth),
            dropout=float(cfg.generator.get("dropout", 0.0) or 0.0),
            act=cfg.generator.get("act", "leaky_relu"),
            norm=cfg.generator.get("norm", "batch"),
            output=cfg.generator.get("output", "log_softplus")).to(device)
        critic = RANCritic(
            sim.dim_x, width=int(cfg.critic.width), depth=int(cfg.critic.depth),
            dropout=float(cfg.critic.get("dropout", 0.0) or 0.0),
            spectral_norm=use_sn, clamp=_optional_float(cfg.critic.get("clamp", 10.0)),
            act=cfg.critic.get("act", "leaky_relu"),
            norm=cfg.critic.get("norm", "layer")).to(device)

        self._pretrain(generator, z_tr[mc_mask_tr], cfg, device)
        opt_gen = make_optimizer(generator.parameters(), cfg.optimizer_generator)
        opt_disc = make_optimizer(critic.parameters(), cfg.optimizer_critic)
        loader = self._make_loader(z_tr, y_tr, lab_tr, sw_tr, wr_tr, batch_size, device)
        sim_reco_bin, data_reco_hist = _reco_binning(
            sim.x[sim_sel], data.x[data_sel], data.w[data_sel],
            int(cfg.reco_val_bins))

        ema = [_GeneratorEMA(generator, h) for h in ema_half_lives]
        snapshots: deque = deque(maxlen=max(snapshot_window, 1))
        names = (["raw"] + [shadow.name for shadow in ema]
                 + ([f"snap{snapshot_window}"] if snapshot_window >= 2 else []))
        bests = {name: _empty_best(theta) for name in names}
        history = []          # (epoch, detector-level val VLC, theta)
        variant_history = []  # (epoch, candidate, detector-level val VLC)
        for epoch in range(epochs):
            d_losses, g_losses = [], []
            grad_sq = torch.zeros(1, device=device)
            grad_n = 0
            for z_b, y_b, lab_b, sw_b, wr_b in loader:
                alt = lab_b.squeeze() == 0
                if int(alt.sum()) < 10:
                    continue

                if not theta_frozen:
                    # search phase: w at the live theta
                    with torch.no_grad():
                        wr_b = wr_b.clone()
                        wr_b[alt] = logw_live(z_b[alt], y_b[alt], theta_param.detach()).exp()
                for _ in range(n_disc):
                    generator.eval()
                    with torch.no_grad():
                        g = _clip(generator(z_b).squeeze(-1), clamp)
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
                    _clip_grad(critic, grad_clip)
                    opt_disc.step()
                    d_losses.append(d_loss.detach())

                for _ in range(m_gen):
                    generator.train()
                    opt_gen.zero_grad(set_to_none=True)
                    z_mc, y_mc, sw_mc = z_b[alt], y_b[alt], sw_b[alt]
                    g, smooth_penalty = _generate(generator, z_mc, smooth)
                    g = _clip(g, clamp)
                    step_theta = not theta_frozen and epoch >= warmup
                    if step_theta:
                        opt_theta.zero_grad(set_to_none=True)
                        wr_mc = logw_live(z_mc, y_mc, theta_param).exp()
                        weff = self._effective(g, wr_mc, sw_mc, eff_clamp)
                        # the weight penalties must not move theta
                        weff_pen = self._effective(g, wr_mc.detach(), sw_mc, eff_clamp)
                    else:
                        weff = self._effective(g, wr_b[alt], sw_mc, eff_clamp)
                        weff_pen = None
                    critic.eval()
                    for p in critic.parameters():
                        p.requires_grad_(False)
                    scores = critic(y_mc).squeeze(-1)
                    for p in critic.parameters():
                        p.requires_grad_(True)
                    g_loss = self._generator_loss(scores, weff, lambda_mean, lambda_var,
                                                  differentiable_norm, weff_pen)
                    if smooth_penalty is not None:
                        g_loss = g_loss + smooth_penalty
                    g_loss.backward()
                    _clip_grad(generator, grad_clip)
                    opt_gen.step()
                    if step_theta:
                        grad = (theta_param.grad.detach() if theta_param.grad is not None
                                else torch.zeros_like(theta_param))
                        grad_sq = grad_sq + grad.pow(2)
                        grad_n += 1
                        opt_theta.step()
                        with torch.no_grad():
                            theta_param.clamp_(lo, hi)
                        if epoch >= warmup + avg_skip:
                            t_now = theta_param.detach()
                            theta_sum = t_now.clone() if theta_sum is None else theta_sum + t_now
                            theta_count = 1 if theta_count is None else theta_count + 1
                    for shadow in ema:
                        shadow.update(generator)
                    g_losses.append(g_loss.detach())

            if self.profile:
                theta = float(theta_param.detach().cpu())
                if grad_n:
                    theta_diag["grad_rms"].append(float((grad_sq / grad_n).sqrt().cpu()))
                if not theta_frozen and epoch + 1 >= warmup + freeze_epochs:
                    theta = (float((theta_sum / theta_count).cpu()) if theta_count
                             else theta)
                    theta_frozen = True
                    with torch.no_grad():
                        theta_param.fill_(theta)
                    # from here on, w at the frozen theta for every Simulation event
                    w_full = ctx.w_exact(theta).astype(np.float32)
                    w_combined[:n_mc] = w_full
                    wr_tr = w_combined[oidx_tr]
                    loader = self._make_loader(z_tr, y_tr, lab_tr, sw_tr, wr_tr,
                                               batch_size, device)
                    for shadow in ema:
                        shadow.reset(generator)
                    snapshots.clear()
                    bests = {name: _empty_best(theta, epoch) for name in names}
                    theta_diag.update(frozen_epoch=epoch + 1, frozen_average=theta,
                                      average_steps=theta_count or 0)
                    ctx.log(f"    [epoch {epoch + 1}] theta frozen at its step average "
                            f"{theta:.4f} over {theta_count or 0} steps; selection starts")
                theta_history.append(theta)
                if ctx.verbose and (epoch + 1) % max(eval_every * 10, 1) == 0:
                    print(f"    [epoch {epoch + 1}] theta = {theta:.4f}")

            # the selection starts at the freeze
            if theta_frozen and ((epoch + 1) % eval_every == 0 or epoch == epochs - 1):
                def score(g_sel):
                    w_reco = g_sel * sw_mc_sel
                    if self.profile:
                        w_reco = w_reco * w_full[sim_sel]
                    if eff_clamp is not None:
                        w_reco = np.clip(w_reco, 0.0, eff_clamp)
                    h_sim = np.bincount(sim_reco_bin, weights=w_reco,
                                        minlength=len(data_reco_hist))
                    return vlc_histograms(data_reco_hist, h_sim / h_sim.sum())

                def consider(name, g_sel, states, norms):
                    reco = score(g_sel)
                    if name != "raw":
                        variant_history.append([epoch + 1, name, reco])
                    if reco < bests[name]["score"]:
                        bests[name] = {"score": reco, "theta": theta, "epoch": epoch,
                                       "variant": name, "states": states, "norms": norms}
                    return reco

                for shadow in ema:
                    g_ema = self._predict_weights(shadow.model, z_sel, clamp, device)
                    if _weights_sane(g_ema):
                        consider(shadow.name, g_ema, [_state(shadow.model)], [1.0])
                g_sel = self._predict_weights(generator, z_sel, clamp, device)
                if not _weights_sane(g_sel):
                    if ctx.verbose and (epoch + 1) % (eval_every * 10) == 0:
                        print(f"    [epoch {epoch + 1:4d}/{epochs}] skipping "
                              f"checkpoint (weight mean={g_sel.mean():.3g})")
                    continue
                reco_vlc = consider("raw", g_sel, [_state(generator)], [1.0])
                history.append([epoch + 1, reco_vlc, theta])
                if snapshot_window >= 2:
                    snapshots.append((_state(generator), float(g_sel.mean())))
                    if len(snapshots) == snapshot_window:
                        g_avg = self._predict_average(generator, snapshots, z_sel,
                                                      clamp, device)
                        consider(f"snap{snapshot_window}", g_avg,
                                 [s for s, _ in snapshots], [m for _, m in snapshots])
                if ctx.verbose and (epoch + 1) % (eval_every * 10) == 0:
                    d = float(torch.stack(d_losses).mean()) if d_losses else float("nan")
                    g = float(torch.stack(g_losses).mean()) if g_losses else float("nan")
                    msg = (f"    [epoch {epoch + 1:4d}/{epochs}] D={d:+.4f} G={g:+.4f} "
                           f"reco_vlc={reco_vlc:.5f} <g>={g_sel.mean():.3f}")
                    print(msg + (f" theta={theta:.3f}" if self.profile else ""))

        best = min(bests.values(), key=lambda b: b["score"])
        if best["states"] is not None:
            theta = best["theta"]
            weights = self._predict_average(generator, zip(best["states"], best["norms"]),
                                            sim.z, clamp, device)
        else:
            weights = self._predict_weights(generator, sim.z, clamp, device)
        logw = np.log(np.clip(weights, 1e-12, None))
        weights = np.exp(logw)
        if not _weights_sane(weights):
            ctx.log(f"    WARNING: final generator looks collapsed "
                    f"(mean={weights.mean():.3g})")
        diagnostics = {"best_val_reco_vlc": best["score"],
                       "best_epoch": best["epoch"] + 1,
                       "val_history": history,
                       "spectral_norm": use_sn,
                       **({"theta_gradient": theta_diag} if self.profile else {}),
                       **weight_summary(weights)}
        if len(names) > 1:
            diagnostics.update(best_variant=best["variant"], variant_history=variant_history,
                               variant_best={k: {"score": v["score"], "epoch": v["epoch"] + 1}
                                             for k, v in bests.items()})
        return MethodResult(
            logw_truth=logw,
            theta=theta if self.profile else None,
            theta_history=theta_history if self.profile else [],
            seconds=time.time() - start,
            diagnostics=diagnostics,
        )

    def _effective(self, g, wr, sw, eff_clamp):
        """The Simulation's detector-level weight g w (Profile RAN) or g."""
        weff = (g * wr * sw) if self.profile else (g * sw)
        if eff_clamp is not None:
            weff = weff.clamp(0.0, eff_clamp)
        return weff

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
            g = _clip(generator(z_t[start:start + 200_000]).squeeze(-1), clamp)
            out.append(g.cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def _predict_average(self, generator, states_norms, z, clamp, device) -> np.ndarray:
        """mean_k g_k(z) / norm_k over saved generator states, restoring the
        live state afterwards. A single state with norm 1 is just g(z)."""
        states_norms = list(states_norms)
        if len(states_norms) == 1 and states_norms[0][1] == 1.0:
            live = _state(generator)
            generator.load_state_dict(states_norms[0][0])
            out = self._predict_weights(generator, z, clamp, device)
            generator.load_state_dict(live)
            return out
        live = _state(generator)
        total = None
        for state, norm in states_norms:
            generator.load_state_dict(state)
            g = self._predict_weights(generator, z, clamp, device) / norm
            total = g if total is None else total + g
        generator.load_state_dict(live)
        return total / len(states_norms)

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
    def _generator_loss(scores, weff, lambda_mean: float, lambda_var: float,
                        differentiable_norm: bool = False, weff_pen=None):
        """WGAN generator loss on weights normalised by their detached batch
        mean (or, with `differentiable_norm`, by the mean itself, which makes
        the term blind to the overall scale), plus (mean - 1)^2 and variance
        penalties on the weights."""
        norm = weff.mean() if differentiable_norm else weff.mean().detach()
        adv = -(weff / (norm + 1e-8) * scores).mean()
        wp = weff if weff_pen is None else weff_pen       # search phase: w detached
        penalty = lambda_mean * (wp.mean() - 1.0) ** 2 + lambda_var * wp.var()
        return adv + penalty


def _optional_float(value) -> Optional[float]:
    return None if value is None else float(value)


def _clip(values: torch.Tensor, upper: Optional[float]) -> torch.Tensor:
    return values if upper is None else values.clamp(0.0, upper)


def _clip_grad(module: torch.nn.Module, max_norm: Optional[float]) -> None:
    if max_norm is not None:
        torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm)


def _state(module: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _empty_best(theta: float, epoch: int = -1) -> dict:
    return {"score": float("inf"), "states": None, "norms": None, "theta": theta,
            "epoch": epoch, "variant": None}


class _Smoothness:
    """lambda * mean(D^2), D the finite-difference slope or curvature of log g
    along z (a random unit direction per event when z has several features)."""

    def __init__(self, lam: float, step: float, order: int):
        if order not in (1, 2):
            raise ValueError(f"ran.smooth_order must be 1 or 2, got {order}")
        self.lam, self.step, self.order = lam, step, order

    @classmethod
    def from_config(cls, cfg) -> Optional["_Smoothness"]:
        lam = float(cfg.get("lambda_smooth", 0.0) or 0.0)
        if lam <= 0.0:
            return None
        return cls(lam, float(cfg.get("smooth_step", 0.1)), int(cfg.get("smooth_order", 2)))

    def shifted(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[1] == 1:
            direction = torch.ones_like(z)
        else:
            direction = F.normalize(torch.randn_like(z), dim=1)
        h = self.step * direction
        shifts = [z, z + h] if self.order == 1 else [z, z - h, z + h]
        return torch.cat(shifts)

    def penalty(self, log_g: torch.Tensor, n: int) -> torch.Tensor:
        """`log_g` holds the log weights of the batch from `shifted`."""
        if self.order == 1:
            d = (log_g[n:] - log_g[:n]) / self.step
        else:
            d = (log_g[n:2 * n] + log_g[2 * n:] - 2.0 * log_g[:n]) / self.step ** 2
        return self.lam * (d ** 2).mean()


def _generate(generator, z, smooth: Optional[_Smoothness]):
    """g(z) and the smoothness penalty (None when off). With the penalty the
    shifted copies go through the generator in the same batch."""
    if smooth is None:
        return generator(z).squeeze(-1), None
    out = generator(smooth.shifted(z)).squeeze(-1)
    return out[:len(z)], smooth.penalty(torch.log(out.clamp_min(1e-6)), len(z))


class _GeneratorEMA:
    """Exponential moving average of the generator's parameters, decay
    2^(-1/half_life) per generator update. Buffers (BatchNorm statistics) are
    copied from the live generator."""

    def __init__(self, generator: torch.nn.Module, half_life: float):
        if half_life <= 0:
            raise ValueError("ran.ema_half_lives must be positive")
        self.name = f"ema{half_life:g}"
        self.decay = 2.0 ** (-1.0 / half_life)
        self.model = copy.deepcopy(generator).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, generator: torch.nn.Module) -> None:
        for p_ema, p in zip(self.model.parameters(), generator.parameters()):
            p_ema.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for b_ema, b in zip(self.model.buffers(), generator.buffers()):
            b_ema.copy_(b)

    @torch.no_grad()
    def reset(self, generator: torch.nn.Module) -> None:
        self.model.load_state_dict(generator.state_dict())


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
