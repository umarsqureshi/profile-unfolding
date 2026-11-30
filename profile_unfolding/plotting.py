"""Figures: unfolded truth spectra, detector-level closure and theta convergence.

Every spectrum is a normalized density. Each method is drawn as the mean over
its runs, with a band combining the spread over runs and the statistical
uncertainty sqrt(sum w^2) in quadrature.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from profile_unfolding.data import Experiment  # noqa: E402
from profile_unfolding.results import ResultBundle, reco_bins, reco_weights  # noqa: E402

STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "font.size": 15,
    "axes.labelsize": 16,
    "legend.fontsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.grid": False,
    "axes.formatter.use_mathtext": True,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
}


def apply_style(use_latex: Optional[bool] = None) -> None:
    """Use LaTeX when `latex` and `dvipng` are available (or when forced)."""
    plt.rcParams.update(STYLE)
    if use_latex is None:
        use_latex = all(shutil.which(b) for b in ("latex", "dvipng"))
    plt.rcParams["text.usetex"] = bool(use_latex)
    if use_latex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{amssymb}"


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{fmt}", bbox_inches="tight")
    plt.close(fig)


def _step(ax, bins, values, **kwargs):
    return ax.step(bins, np.append(values, values[-1]), where="post", **kwargs)


def _density(values, bins, weights=None):
    hist, _ = np.histogram(values, bins=bins, weights=weights)
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / (total * np.diff(bins)) if total > 0 else hist


def _density_stat(values, bins, weights):
    """sqrt(sum w^2) per bin, with the density normalisation held fixed."""
    weights = np.asarray(weights, dtype=np.float64)
    sumw2, _ = np.histogram(values, bins=bins, weights=weights ** 2)
    total = np.histogram(values, bins=bins, weights=weights)[0].sum()
    err = np.sqrt(sumw2)
    return err / (total * np.diff(bins)) if total > 0 else err


def _band(values, bins, run_weights):
    """Mean over runs and its uncertainty. The runs reweight the same events,
    so the statistical term is the per-run one (RMS over runs)."""
    hists = np.stack([_density(values, bins, w) for w in run_weights])
    stat = np.sqrt(np.mean([_density_stat(values, bins, w) ** 2
                            for w in run_weights], axis=0))
    return hists.mean(axis=0), np.hypot(hists.std(axis=0), stat)


def _ratio_figure(split_ratio: bool):
    """Main panel over one ratio panel, or over a profiled and an unprofiled one.
    Returns the figure, the main axes and {profiled: ratio axes}."""
    if split_ratio:
        fig, (ax, ax_prof, ax_unprof) = plt.subplots(
            3, 1, figsize=(8.5, 10), height_ratios=[3, 1.3, 1.3],
            sharex=True, gridspec_kw={"hspace": 0.06})
        return fig, ax, {True: ax_prof, False: ax_unprof}
    fig, (ax, ax_ratio) = plt.subplots(
        2, 1, figsize=(8.5, 7), height_ratios=[3, 1],
        sharex=True, gridspec_kw={"hspace": 0.06})
    return fig, ax, {True: ax_ratio, False: ax_ratio}


def _finish_ratio_axes(fig, ax, ratio_axes, reference, xlabel, ratio_ylim,
                       unprofiled_ylim=None) -> None:
    ax_prof, ax_unprof = ratio_axes[True], ratio_axes[False]
    for ax_r in {ax_prof, ax_unprof}:
        ax_r.axhline(1.0, color="black", lw=0.8, ls=":")
    ax_unprof.set_xlabel(xlabel)
    if ax_prof is ax_unprof:
        ax_prof.set_ylim(*ratio_ylim)
        ax_prof.set_ylabel(f"Ratio to {reference}")
        return
    ax_prof.set_ylim(*ratio_ylim)
    ax_prof.set_ylabel(f"Profiled/{reference}", fontsize=14)
    ax_unprof.set_ylim(*(unprofiled_ylim or ratio_ylim))
    ax_unprof.set_ylabel(f"Unprofiled/{reference}", fontsize=14)
    fig.align_ylabels([ax, ax_prof, ax_unprof])


def _draw_methods(ax, ratio_axes, edges, values, reference, bundles, weights_of):
    """Draws each method's band; returns {method key: (mean, err)}."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    bands = {}
    for bundle in bundles:
        mean, err = _band(values, edges, [weights_of(bundle, run) for run in bundle.runs])
        bands[bundle.key] = (mean, err)
        _step(ax, edges, mean, color=bundle.color, lw=1.5, label=bundle.label)
        ax.fill_between(centers, mean - err, mean + err, step="mid",
                        color=bundle.color, alpha=0.15, lw=0)
        ratio = np.divide(mean, reference, out=np.ones_like(mean), where=reference > 0)
        ratio_err = np.divide(err, reference, out=np.zeros_like(err), where=reference > 0)
        ax_r = ratio_axes[bool(bundle.profile)]
        _step(ax_r, edges, ratio, color=bundle.color, lw=1.5)
        ax_r.fill_between(centers, ratio - ratio_err, ratio + ratio_err, step="mid",
                          color=bundle.color, alpha=0.15, lw=0)
    return bands


def plot_truth_comparison(exp: Experiment, bundles: list[ResultBundle], bins: dict,
                          out_dir: Path, split: str = "test", split_ratio: bool = True,
                          ratio_ylim=(0.7, 1.3), unprofiled_ylim=None,
                          xlims: Optional[dict] = None) -> None:
    """Unfolded spectra against the Data truth. `xlims` sets an observable's axis
    range only (a None end keeps the bin edge): the bins, and so the VLC, are
    unchanged. The plotted histograms go to truth_comparison_<observable>.npz."""
    sim_idx = exp.split_idx("sim", split)
    sim = exp.sim[sim_idx]
    data = exp.subset("data", split)
    for obs in exp.observables_z:
        edges = bins[obs.name]
        truth_values, sim_values = obs(data.z_phys), obs(sim.z_phys)
        fig, ax, ratio_axes = _ratio_figure(split_ratio)
        h_truth = _density(truth_values, edges, data.w)
        _step(ax, edges, h_truth, color="black", lw=2.0, label="Data truth")
        h_sim = _density(sim_values, edges, sim.w)
        _step(ax, edges, h_sim, color="darkorange", lw=1.4, ls="--", label="Simulation")
        bands = _draw_methods(ax, ratio_axes, edges, sim_values, h_truth, bundles,
                              lambda b, run: run.normalised_weights(sim_idx) * sim.w)
        _step(ratio_axes[False], edges, np.divide(h_sim, h_truth, out=np.ones_like(h_sim),
                                                  where=h_truth > 0),
              color="darkorange", lw=1.2, ls="--")
        _finish_ratio_axes(fig, ax, ratio_axes, "Truth", obs.label, ratio_ylim,
                           unprofiled_ylim)
        ax.set_ylabel("Normalized Density")
        lo, hi = (xlims or {}).get(obs.name, (None, None))
        xlim = (edges[0] if lo is None else lo, edges[-1] if hi is None else hi)
        ax.set_xlim(*xlim)
        # leave room above the curves for the legend
        rows = -(-len(ax.get_legend_handles_labels()[1]) // 2)
        ax.set_ylim(top=(1.0 + 0.14 * rows) * ax.get_ylim()[1])
        ax.legend(ncols=2, loc="upper right")
        _save(fig, out_dir, f"truth_comparison_{obs.name}")
        np.savez(out_dir / f"truth_comparison_{obs.name}.npz", edges=edges, xlim=xlim,
                 truth=h_truth, simulation=h_sim, methods=[b.key for b in bundles],
                 labels=[b.label for b in bundles],
                 **{f"{key}_{part}": arr for key, band in bands.items()
                    for part, arr in zip(("mean", "err"), band)})


def plot_reco_closure(exp: Experiment, bundles: list[ResultBundle], wgrids: dict,
                      out_dir: Path, split: str = "test", n_bins: int = 50,
                      split_ratio: bool = True, ratio_ylim=(0.7, 1.3),
                      unprofiled_ylim=None, xlims: Optional[dict] = None,
                      sims: Optional[dict] = None) -> None:
    """Reweighted Simulation against the Data at detector level. Profiled
    methods include w at their fitted theta; `wgrids` maps each method label
    to the w-grid it was fitted with. `xlims` overrides an observable's range.
    `sims` maps a method label to the Simulation of its run (default
    `exp.sim`), for runs with a different `nuisance.sim_prior`."""
    sim_idx = exp.split_idx("sim", split)
    sim = exp.sim[sim_idx]
    data = exp.subset("data", split)
    all_edges = reco_bins(exp, split, n_bins, xlims)

    def weights_of(bundle, run):
        return reco_weights(bundle, run, exp, sim_idx, wgrids.get(bundle.label))

    for obs in exp.observables_x:
        data_values, sim_values = obs(data.x_phys), obs(sim.x_phys)
        edges = all_edges[obs.name]
        fig, ax, ratio_axes = _ratio_figure(split_ratio)
        h_data = _density(data_values, edges, data.w)
        _step(ax, edges, h_data, color="black", lw=2.0, label="Data")
        h_sim = _density(sim_values, edges, sim.w)
        _step(ax, edges, h_sim, color="darkorange", lw=1.4, ls="--", label="Simulation")
        for bundle in bundles:
            own = (sims or {}).get(bundle.label, exp.sim)
            _draw_methods(ax, ratio_axes, edges, obs(own.x_phys[sim_idx]), h_data,
                          [bundle], weights_of)
        _step(ratio_axes[False], edges, np.divide(h_sim, h_data, out=np.ones_like(h_sim),
                                                  where=h_data > 0),
              color="darkorange", lw=1.2, ls="--")
        _finish_ratio_axes(fig, ax, ratio_axes, "Data", obs.label, ratio_ylim,
                           unprofiled_ylim)
        ax.set_yscale("log")
        ax.set_ylabel("Normalized Density")
        # leave room below the curves for the legend
        rows = -(-len(ax.get_legend_handles_labels()[1]) // 2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(bottom=lo * (lo / hi) ** (0.14 * rows))
        ax.legend(ncols=2, loc="lower center")
        _save(fig, out_dir, f"reco_closure_{obs.name}")


def plot_theta_convergence(exp: Experiment, bundles: list[ResultBundle],
                           out_dir: Path) -> None:
    """Mean and spread over runs of theta against the fraction of each method's
    nuisance updates (the methods update on different schedules)."""
    profiled = [b for b in bundles if b.profile and any(r.theta_history for r in b.runs)]
    if not profiled:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for bundle in profiled:
        histories = [np.asarray(r.theta_history, dtype=np.float64)
                     for r in bundle.runs if len(r.theta_history)]
        length = max(len(h) for h in histories)
        grid = np.linspace(0.0, 1.0, length)
        runs = np.stack([np.interp(grid, np.linspace(0.0, 1.0, len(h)), h)
                         for h in histories])
        mean, std = runs.mean(axis=0), runs.std(axis=0)
        ax.plot(grid, mean, color=bundle.color, lw=2.0, label=bundle.label)
        ax.fill_between(grid, mean - std, mean + std, color=bundle.color, alpha=0.2, lw=0)
    ax.axhline(exp.nuisance.true_value, color="black", ls="--", lw=1.4,
               label=f"True value ({exp.nuisance.true_value:g})")
    ax.set_xlabel("Fraction of nuisance updates")
    ax.set_ylabel(r"$\widehat{\theta}$")
    ax.legend()
    _save(fig, out_dir, "theta_convergence")


def default_w_diagnostic_thetas(exp: Experiment) -> list[float]:
    """Four values across the search range, with the true value replacing the
    nearest one."""
    lo, hi = exp.nuisance.search_range
    thetas = list(np.linspace(lo, hi, 5)[1:])
    nearest = int(np.argmin(np.abs(np.asarray(thetas) - exp.nuisance.true_value)))
    thetas[nearest] = exp.nuisance.true_value
    return sorted(float(t) for t in thetas)


def plot_w_diagnostic(exp: Experiment, wfunc, out_dir: Path, plot_cfg=None,
                      split: str = "test", n_bins: int = 50,
                      name: str = "w_diagnostic") -> None:
    """Detector-level check of the w-function alone: does w(theta_true)
    reweight the Simulation to the Data at theta_true? One page per theta_true.

    The Data events are simulated at theta_true; the unweighted Simulation is
    drawn for reference. The two reweighted Simulation curves carry the true
    truth weights nu*, so `nu* x true response` (every Simulation event
    simulated at theta_true) differs from the Data only by statistics, and
    `nu* x w(theta_true)` (`w_on`) differs from it by the error of w. Writes
    `<name>.pdf` (all pages) and `<name>_theta<value>.png`.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    plot_cfg = plot_cfg or {}
    thetas = plot_cfg.get("w_diagnostic_thetas", None) or default_w_diagnostic_thetas(exp)
    ratio_ylim = tuple(plot_cfg.get("w_diagnostic_ratio_ylim", (0.8, 1.2)))
    xlims = {k: tuple(v) for k, v in (plot_cfg.get("reco_xlims", None) or {}).items()}

    sim = exp.sim[exp.split_idx("sim", split)]
    data = exp.subset("data", split)
    nu_star = exp.truth_ratio(sim.z_phys) * sim.w
    nu_star = nu_star / nu_star.mean()

    # one binning for every page, from the Data at the configured true value
    edges = {}
    for obs in exp.observables_x:
        if obs.name in xlims:
            lo, hi = xlims[obs.name]
        elif obs.xlims:
            lo, hi = obs.xlims
        else:
            lo, hi = np.quantile(obs(data.x_phys), obs.qlims)
        edges[obs.name] = np.linspace(lo, hi, n_bins + 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    n_obs = len(exp.observables_x)
    with PdfPages(out_dir / f"{name}.pdf") as pdf:
        for theta in thetas:
            theta = float(theta)
            x_data = exp.simulate(data.idx, np.full(len(data), theta))
            x_true = exp.simulate(sim.idx, np.full(len(sim), theta))
            w = wfunc.w_on(sim, theta)
            curves = [
                (x_true, nu_star, "gray",
                 r"$\nu^* \times$ true response at $\theta_\mathrm{true}$"),
                (sim.x_phys, nu_star * w, "tab:blue",
                 r"$\nu^* \times w(\theta_\mathrm{true})$"),
            ]
            data_label = r"Data at $\theta_\mathrm{true}$"

            fig, axes = plt.subplots(
                2, n_obs, figsize=(7.5 * n_obs, 7), height_ratios=[3, 1],
                sharex="col", squeeze=False, gridspec_kw={"hspace": 0.06, "wspace": 0.28})
            for col, obs in enumerate(exp.observables_x):
                ax, ax_r = axes[0, col], axes[1, col]
                e = edges[obs.name]
                centers = 0.5 * (e[:-1] + e[1:])
                h_data = _density(obs(x_data), e, data.w)
                err_data = _density_stat(obs(x_data), e, data.w)
                _step(ax, e, h_data, color="black", lw=2.0, label=data_label)
                safe = np.where(h_data > 0, h_data, 1.0)
                ax_r.fill_between(centers, 1 - err_data / safe, 1 + err_data / safe,
                                  step="mid", color="black", alpha=0.12, lw=0)
                h_sim = _density(obs(sim.x_phys), e, sim.w)
                _step(ax, e, h_sim, color="darkorange", lw=1.4, ls="--", label="Simulation")
                _step(ax_r, e, np.where(h_data > 0, h_sim / safe, 1.0),
                      color="darkorange", lw=1.2, ls="--")
                for x_values, weights, color, label in curves:
                    values = obs(x_values)
                    h = _density(values, e, weights)
                    err = _density_stat(values, e, weights)
                    _step(ax, e, h, color=color, lw=1.5, label=label)
                    ax.fill_between(centers, h - err, h + err, step="mid",
                                    color=color, alpha=0.15, lw=0)
                    ratio = np.where(h_data > 0, h / safe, 1.0)
                    _step(ax_r, e, ratio, color=color, lw=1.5)
                    ax_r.fill_between(centers, ratio - err / safe, ratio + err / safe,
                                      step="mid", color=color, alpha=0.15, lw=0)
                ax.set_yscale("log")
                ax.set_xlim(e[0], e[-1])
                lo_y, hi_y = ax.get_ylim()
                ax.set_ylim(bottom=lo_y * (lo_y / hi_y) ** 0.3)
                ax_r.axhline(1.0, color="black", lw=0.8, ls=":")
                ax_r.set_ylim(*ratio_ylim)
                ax_r.set_xlabel(obs.label)
                if col == 0:
                    ax.set_ylabel("Normalized Density")
                    ax_r.set_ylabel("Ratio to Data")
                    ax.legend(loc="lower center")
            nu = exp.nuisance
            reference = (r"Simulation $\theta \sim \mathcal{U}[%g, %g]$" % nu.train_range
                         if nu.sim_prior else rf"Simulation $\theta = {nu.nominal:g}$")
            fig.suptitle(rf"$\theta_\mathrm{{true}} = {theta:.3g}$ ({reference})", y=0.94)
            pdf.savefig(fig, bbox_inches="tight")
            fig.savefig(out_dir / f"{name}_theta{theta:.3f}.png", bbox_inches="tight")
            plt.close(fig)


def plot_all(exp: Experiment, bundles: list[ResultBundle], bins: dict, wgrids: dict,
             out_dir: Path, plot_cfg, split: str = "test",
             wfuncs: Optional[dict] = None, sims: Optional[dict] = None) -> None:
    """All figures. `wfuncs` maps a name to each (w-function, its experiment);
    each gets a `w_diagnostic` (suffixed with the name when there are several),
    unless `plot.w_diagnostic` is false. `sims` is passed to the reco closure."""
    apply_style(plot_cfg.get("latex", None))
    split_ratio = bool(plot_cfg.get("split_ratio", True))
    plot_truth_comparison(
        exp, bundles, bins, out_dir, split=split, split_ratio=split_ratio,
        ratio_ylim=tuple(plot_cfg.get("truth_ratio_ylim", (0.7, 1.3))),
        unprofiled_ylim=_maybe_tuple(plot_cfg.get("truth_unprofiled_ylim", None)),
        xlims={k: tuple(v) for k, v in (plot_cfg.get("truth_xlims", None) or {}).items()})
    n_bins = len(next(iter(bins.values()))) - 1
    plot_reco_closure(
        exp, bundles, wgrids, out_dir, split=split, n_bins=n_bins,
        split_ratio=split_ratio,
        ratio_ylim=tuple(plot_cfg.get("reco_ratio_ylim", (0.7, 1.3))),
        unprofiled_ylim=_maybe_tuple(plot_cfg.get("reco_unprofiled_ylim", None)),
        xlims={k: tuple(v) for k, v in (plot_cfg.get("reco_xlims", None) or {}).items()},
        sims=sims)
    plot_theta_convergence(exp, bundles, out_dir)
    if wfuncs and plot_cfg.get("w_diagnostic", True):
        for key, (wfunc, w_exp) in wfuncs.items():
            plot_w_diagnostic(w_exp, wfunc, out_dir, plot_cfg, split=split, n_bins=n_bins,
                              name="w_diagnostic" if len(wfuncs) == 1
                              else f"w_diagnostic_{key}")


def _maybe_tuple(value):
    return None if value is None else tuple(value)
