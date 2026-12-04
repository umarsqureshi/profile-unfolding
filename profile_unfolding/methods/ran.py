"""RAN and Profile RAN: adversarial reweighting of the Simulation.

The generator g(z) reweights particle-level Simulation events; the critic
compares the reweighted detector-level Simulation with the Data. Profile RAN
uses the effective weight g(z) w(z, x, theta) and profiles theta on the shared
grid. Each minibatch mixes Simulation and Data events from the training
splits. The checkpoint is selected without particle-level information, by the
detector-level VLC between the reweighted Simulation and the Data on the
validation split.

`adversary: wgan` (default) is WGAN-GP with a (mean - 1)^2 and variance
penalty on the weights. `adversary: bce` is the OmniRAN game: a balanced
weighted-BCE discriminator, and a generator that sees the detached logits
through weights normalised to unit mean, denominator included, so the game is
blind to the weight scale and needs no penalty (`bce_generator`:
non_saturating or minimax).

Stabilizers and regularizers, all off by default:
  generator_every  update the generator on every k-th minibatch only
  ema_half_lives   exponential moving averages of the generator (half-lives
                   in generator updates), scored as selection candidates
  snapshot_window  the average of the last k raw snapshots' normalised
                   weights, scored as a selection candidate
  lambda_smooth    lambda * mean(D^2), D the finite-difference slope
                   (smooth_order 1) or curvature (2) of log g along z, with
                   step smooth_step in network-input units
  differentiable_norm
                   WGAN: normalise the generator's weights by their batch
                   mean without detaching it, so the adversarial term cannot
                   move the overall weight scale (only the penalties set it)
`truth_diagnostic` logs the particle-level VLC of every candidate on the
validation split; it is never used for the selection.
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
        warmup = int(cfg.theta_warmup_epochs)
        update_every = int(cfg.theta_update_every)
        adversary = str(cfg.get("adversary", "wgan"))
        if adversary not in ("wgan", "bce"):
            raise ValueError(f"ran.adversary must be 'wgan' or 'bce', got '{adversary}'")
        bce_generator = str(cfg.get("bce_generator", "non_saturating"))
        if bce_generator not in ("non_saturating", "minimax"):
            raise ValueError(f"ran.bce_generator must be 'non_saturating' or 'minimax', "
                             f"got '{bce_generator}'")
        generator_every = int(cfg.get("generator_every", 1))
        smooth = _Smoothness.from_config(cfg)
        ema_half_lives = [float(h) for h in (cfg.get("ema_half_lives", None) or [])]
        snapshot_window = int(cfg.get("snapshot_window", 0) or 0)
        scale_free = adversary == "bce"
        # normalise the generator's weights by a batch mean that carries the
        # gradient, so the adversarial term exerts no force on the scale
        differentiable_norm = bool(cfg.get("differentiable_norm", False))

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
        truth_diag = (_TruthDiagnostic(exp, sim_sel, data_sel)
                      if cfg.get("truth_diagnostic", False) else None)

        ema = [_GeneratorEMA(generator, h) for h in ema_half_lives]
        snapshots: deque = deque(maxlen=max(snapshot_window, 1))
        names = (["raw"] + [shadow.name for shadow in ema]
                 + ([f"snap{snapshot_window}"] if snapshot_window >= 2 else []))
        bests = {name: _empty_best(theta) for name in names}
        history = []          # (epoch, detector-level val VLC, theta)
        variant_history = []  # (epoch, candidate, detector-level val VLC)
        truth_history = []    # (epoch, candidate, particle-level val VLC)
        minibatch = 0
        for epoch in range(epochs):
            d_losses, g_losses = [], []
            for z_b, y_b, lab_b, sw_b, wr_b in loader:
                alt = lab_b.squeeze() == 0
                if int(alt.sum()) < 10:
                    continue
                minibatch += 1

                if adversary == "wgan":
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
                else:
                    z_mc = z_b[alt]
                    for _ in range(n_disc):
                        generator.eval()
                        with torch.no_grad():
                            weff = self._effective(_clip(generator(z_mc).squeeze(-1), clamp),
                                                   wr_b[alt], sw_b[alt], eff_clamp)
                        critic.train()
                        opt_disc.zero_grad(set_to_none=True)
                        d_loss = _bce_discriminator_loss(critic(y_b).squeeze(-1), lab_b,
                                                         weff, sw_b)
                        d_loss.backward()
                        _clip_grad(critic, grad_clip)
                        opt_disc.step()
                        d_losses.append(d_loss.detach())

                if (minibatch - 1) % generator_every != 0:
                    continue
                if adversary == "bce":
                    critic.eval()
                    with torch.no_grad():
                        logits_mc = critic(y_b[alt]).squeeze(-1)
                for _ in range(m_gen):
                    generator.train()
                    opt_gen.zero_grad(set_to_none=True)
                    z_mc, y_mc, sw_mc = z_b[alt], y_b[alt], sw_b[alt]
                    g, smooth_penalty = _generate(generator, z_mc, smooth)
                    g = _clip(g, clamp)
                    weff = self._effective(g, wr_b[alt], sw_mc, eff_clamp)
                    if adversary == "wgan":
                        critic.eval()
                        for p in critic.parameters():
                            p.requires_grad_(False)
                        scores = critic(y_mc).squeeze(-1)
                        for p in critic.parameters():
                            p.requires_grad_(True)
                        g_loss = self._generator_loss(scores, weff, lambda_mean, lambda_var,
                                                      differentiable_norm)
                    else:
                        g_loss = _bce_generator_loss(logits_mc, weff, bce_generator)
                        if lambda_mean or lambda_var:
                            g_loss = g_loss + (lambda_mean * (weff.mean() - 1.0) ** 2
                                               + lambda_var * weff.var())
                    if smooth_penalty is not None:
                        g_loss = g_loss + smooth_penalty
                    g_loss.backward()
                    _clip_grad(generator, grad_clip)
                    opt_gen.step()
                    for shadow in ema:
                        shadow.update(generator)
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
                    # the averages restart from the live generator
                    for shadow in ema:
                        shadow.reset(generator)
                    snapshots.clear()
                theta_history.append(theta)
                if first:
                    # the objective has changed: restart selection and optimizers
                    ctx.log(f"    [epoch {epoch + 1}] first theta update -> "
                            f"{theta:.4f}; resetting selection + optimizers")
                    bests = {name: _empty_best(theta, epoch) for name in names}
                    opt_gen = make_optimizer(generator.parameters(), cfg.optimizer_generator)
                    opt_disc = make_optimizer(critic.parameters(), cfg.optimizer_critic)
                elif theta_history[-2] != theta:
                    ctx.log(f"    [epoch {epoch + 1}] theta "
                            f"{theta_history[-2]:.4f} -> {theta:.4f}")

            if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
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
                    if truth_diag is not None:
                        truth_history.append([epoch + 1, name, truth_diag(g_sel)])
                    if reco < bests[name]["score"]:
                        bests[name] = {"score": reco, "theta": theta, "epoch": epoch,
                                       "variant": name, "states": states, "norms": norms}
                    return reco

                for shadow in ema:
                    g_ema = self._predict_weights(shadow.model, z_sel, clamp, device)
                    if _weights_sane(g_ema, scale_free=scale_free):
                        consider(shadow.name, g_ema, [_state(shadow.model)], [1.0])
                g_sel = self._predict_weights(generator, z_sel, clamp, device)
                if not _weights_sane(g_sel, scale_free=scale_free):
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
        variants = {}
        if cfg.get("export_variants", False):
            for name, cand in bests.items():
                if cand["states"] is not None:
                    w_c = self._predict_average(generator, zip(cand["states"], cand["norms"]),
                                                sim.z, clamp, device)
                    variants[name] = {"logw": np.log(np.clip(w_c, 1e-12, None)),
                                      "epoch": cand["epoch"] + 1, "score": cand["score"],
                                      "theta": cand["theta"]}
        logw = np.log(np.clip(weights, 1e-12, None))
        weights = np.exp(logw)
        if not _weights_sane(weights, scale_free=scale_free):
            ctx.log(f"    WARNING: final generator looks collapsed "
                    f"(mean={weights.mean():.3g})")
        diagnostics = {"best_val_reco_vlc": best["score"],
                       "best_epoch": best["epoch"] + 1,
                       "val_history": history,
                       "spectral_norm": use_sn,
                       **weight_summary(weights)}
        if len(names) > 1:
            diagnostics.update(best_variant=best["variant"], variant_history=variant_history,
                               variant_best={k: {"score": v["score"], "epoch": v["epoch"] + 1}
                                             for k, v in bests.items()})
        if truth_diag is not None:
            diagnostics["truth_history"] = truth_history
        return MethodResult(
            logw_truth=logw,
            theta=theta if self.profile else None,
            theta_history=theta_history if self.profile else [],
            seconds=time.time() - start,
            diagnostics=diagnostics,
            variants=variants,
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
                        differentiable_norm: bool = False):
        """WGAN generator loss on weights normalised by their detached batch
        mean (or, with `differentiable_norm`, by the mean itself, which makes
        the term blind to the overall scale), plus (mean - 1)^2 and variance
        penalties on the weights."""
        norm = weff.mean() if differentiable_norm else weff.mean().detach()
        adv = -(weff / (norm + 1e-8) * scores).mean()
        penalty = lambda_mean * (weff.mean() - 1.0) ** 2 + lambda_var * weff.var()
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


def _mean_one(weights: torch.Tensor) -> torch.Tensor:
    """weights / mean(weights), differentiable through the mean; dividing by
    the detached maximum first only protects the floating-point range."""
    scale = weights.detach().max().clamp_min(torch.finfo(weights.dtype).tiny)
    scaled = weights / scale
    return scaled / scaled.mean()


def _bce_discriminator_loss(logits, labels, weights_mc, sample_w):
    """1/2 E_data[sw softplus(-s)] + 1/2 E_sim[u softplus(s)], u the detached
    Simulation weights at unit mean (Simulation rows of the batch, in order)."""
    truth = labels.squeeze() == 1
    s = logits.double()
    sw_d = sample_w[truth].double()
    real = (sw_d * F.softplus(-s[truth])).sum() / sw_d.sum().clamp_min(1e-300)
    fake = (_mean_one(weights_mc.detach().double()) * F.softplus(s[~truth])).mean()
    return 0.5 * (real + fake)


def _bce_generator_loss(logits_mc, weff, kind: str):
    """The generator's BCE objective on detached logits, through unit-mean
    weights: non_saturating 1/2 E[u softplus(-s)], minimax -1/2 E[u softplus(s)]."""
    u = _mean_one(weff.double())
    s = logits_mc.detach().double()
    if kind == "minimax":
        return -0.5 * (u * F.softplus(s)).mean()
    return 0.5 * (u * F.softplus(-s)).mean()


class _TruthDiagnostic:
    """Particle-level VLC of the reweighted validation Simulation against the
    validation Data truth (first truth observable, 50 bins). Diagnostic only."""

    def __init__(self, exp, sim_sel, data_sel, n_bins: int = 50):
        obs = exp.observables_z[0]
        self.x_sim = obs(exp.sim.z_phys[sim_sel])
        self.w_sim = exp.sim.w[sim_sel]
        x_data = obs(exp.data.z_phys[data_sel])
        lo, hi = (obs.xlims if obs.xlims else
                  np.quantile(np.concatenate([x_data, self.x_sim]), obs.qlims))
        self.bins = np.linspace(lo, hi, n_bins + 1)
        h, _ = np.histogram(x_data, bins=self.bins, weights=exp.data.w[data_sel])
        self.h_data = h / h.sum()

    def __call__(self, g: np.ndarray) -> float:
        h, _ = np.histogram(self.x_sim, bins=self.bins, weights=g * self.w_sim)
        return vlc_histograms(self.h_data, h / h.sum())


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


def _weights_sane(weights: np.ndarray, mean_lo: float = 0.1, mean_hi: float = 10.0,
                  scale_free: bool = False) -> bool:
    """Reject a collapsed generator before it can be selected. The BCE game
    leaves the weight scale free, so there only a finite, positive and
    non-degenerate output is required."""
    mean = float(np.mean(weights))
    if scale_free:
        return (bool(np.all(np.isfinite(weights))) and mean > 0.0
                and float(np.std(weights)) > 0.0)
    return np.isfinite(mean) and mean_lo <= mean <= mean_hi and float(np.std(weights)) > 0.0
