"""Evaluation and reporting, identical for every method."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from profile_unfolding.data import Experiment
from profile_unfolding.methods import METHODS
from profile_unfolding.methods.base import MethodResult
from profile_unfolding.metrics import aggregate, evaluate_truth, vlc_divergence, weight_summary


@dataclass
class ResultBundle:
    """All runs of one method."""

    key: str
    label: str
    color: str
    profile: bool
    runs: list[MethodResult] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    per_run: dict = field(default_factory=dict)
    #: detector-level VLC against the Data, per detector observable
    reco_metrics: dict = field(default_factory=dict)
    reco_per_run: dict = field(default_factory=dict)

    @classmethod
    def for_method(cls, key: str) -> "ResultBundle":
        spec = METHODS[key]
        return cls(key=key, label=spec.label, color=spec.color, profile=spec.profile)

    @property
    def thetas(self) -> list[float]:
        return [r.theta for r in self.runs if r.theta is not None]

    def theta_aggregate(self) -> Optional[dict]:
        return aggregate(self.thetas) if self.thetas else None

    def seconds(self) -> dict:
        return aggregate([r.seconds for r in self.runs])


def shared_bins(exp: Experiment, split: str, n_bins: int) -> dict:
    """One binning per truth observable, shared by all methods."""
    bins = {}
    sim = exp.subset("sim", split)
    data = exp.subset("data", split)
    for obs in exp.observables_z:
        joint = np.concatenate([obs(data.z_phys), obs(sim.z_phys)])
        lo, hi = obs.xlims if obs.xlims else np.quantile(joint, obs.qlims)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(joint.min()), float(joint.max()) + 1e-9
        bins[obs.name] = np.linspace(lo, hi, n_bins + 1)
    return bins


def evaluate_bundle(bundle: ResultBundle, exp: Experiment, split: str,
                    bins: dict) -> ResultBundle:
    sim_idx = exp.split_idx("sim", split)
    sim = exp.sim[sim_idx]
    data = exp.subset("data", split)
    per_run: dict[str, dict[str, list[float]]] = {}
    for run in bundle.runs:
        weights = run.normalised_weights(sim_idx) * sim.w
        for obs in exp.observables_z:
            scores = evaluate_truth(obs(data.z_phys), obs(sim.z_phys),
                                    weights_truth=data.w, weights_unfolded=weights,
                                    bins=bins[obs.name])
            scores.update(weight_summary(weights))
            for name, value in scores.items():
                per_run.setdefault(obs.name, {}).setdefault(name, []).append(value)
    bundle.per_run = per_run
    bundle.metrics = {obs_name: {name: aggregate(values) for name, values in m.items()}
                      for obs_name, m in per_run.items()}
    return bundle


def baseline_metrics(exp: Experiment, split: str, bins: dict) -> dict:
    """Metrics of the unweighted Simulation."""
    sim = exp.subset("sim", split)
    data = exp.subset("data", split)
    return {obs.name: evaluate_truth(obs(data.z_phys), obs(sim.z_phys),
                                     weights_truth=data.w, weights_unfolded=sim.w,
                                     bins=bins[obs.name])
            for obs in exp.observables_z}


def statistical_floor(exp: Experiment, split: str, bins: dict,
                      n_trials: int = 100, seed: int = 0) -> dict:
    """Metric values from finite statistics alone: two random halves of the
    Data truth compared with each other (variance halved for full samples)."""
    data = exp.subset("data", split)
    rng = np.random.default_rng(seed)
    out = {}
    for obs in exp.observables_z:
        values, weights = obs(data.z_phys), data.w
        n = len(values)
        vlc, chi2 = [], []
        for _ in range(n_trials):
            perm = rng.permutation(n)
            a, b = perm[: n // 2], perm[n // 2:]
            scores = evaluate_truth(values[a], values[b], weights_truth=weights[a],
                                    weights_unfolded=weights[b], bins=bins[obs.name])
            vlc.append(scores["vlc"])
            chi2.append(scores["chi2"])
        out[obs.name] = {"vlc": float(np.mean(vlc)) / 2,
                         "chi2": float(np.mean(chi2)) / 2}
    return out


def reco_xlims(plot_cfg) -> dict:
    """`plot.reco_xlims` as {observable: (lo, hi)}."""
    return {k: tuple(v) for k, v in (plot_cfg.get("reco_xlims", None) or {}).items()}


def reco_bins(exp: Experiment, split: str, n_bins: int,
              xlims: Optional[dict] = None) -> dict:
    """One binning per detector observable, the one the reco closure plots use:
    `xlims` (plot.reco_xlims), else the observable's own range, else quantiles."""
    sim = exp.subset("sim", split)
    data = exp.subset("data", split)
    bins = {}
    for obs in exp.observables_x:
        if xlims and obs.name in xlims:
            lo, hi = xlims[obs.name]
        elif obs.xlims:
            lo, hi = obs.xlims
        else:
            lo, hi = np.quantile(np.concatenate([obs(data.x_phys), obs(sim.x_phys)]),
                                 obs.qlims)
        bins[obs.name] = np.linspace(lo, hi, n_bins + 1)
    return bins


def reco_weights(bundle: ResultBundle, run: MethodResult, exp: Experiment,
                 sim_idx: np.ndarray, wgrid=None) -> np.ndarray:
    """Detector-level weights of one run on the Simulation events `sim_idx`:
    nu, times w at the fitted theta for a profiled method."""
    weights = run.normalised_weights(sim_idx) * exp.sim.w[sim_idx]
    if bundle.profile and run.theta is not None and wgrid is not None:
        weights = weights * wgrid.sim_at(run.theta)[sim_idx]
    return weights


def evaluate_reco(bundle: ResultBundle, exp: Experiment, split: str, bins: dict,
                  wgrid=None, sim=None) -> ResultBundle:
    """VLC between the reweighted Simulation and the Data for every detector
    observable, with the binning of the reco closure plots. `sim` is the
    Simulation of the method's own run (default `exp.sim`)."""
    sim_idx = exp.split_idx("sim", split)
    own = (exp.sim if sim is None else sim)[sim_idx]
    data = exp.subset("data", split)
    per_run: dict[str, dict[str, list[float]]] = {}
    for run in bundle.runs:
        weights = reco_weights(bundle, run, exp, sim_idx, wgrid)
        for obs in exp.observables_x:
            vlc = vlc_divergence(obs(data.x_phys), obs(own.x_phys), weights_p=data.w,
                                 weights_q=weights, bins=bins[obs.name])
            per_run.setdefault(obs.name, {}).setdefault("vlc", []).append(vlc)
    bundle.reco_per_run = per_run
    bundle.reco_metrics = {obs_name: {name: aggregate(values) for name, values in m.items()}
                           for obs_name, m in per_run.items()}
    return bundle


def reco_baseline(exp: Experiment, split: str, bins: dict) -> dict:
    """Detector-level VLC of the unweighted Simulation."""
    sim = exp.subset("sim", split)
    data = exp.subset("data", split)
    return {obs.name: {"vlc": vlc_divergence(obs(data.x_phys), obs(sim.x_phys),
                                             weights_p=data.w, weights_q=sim.w,
                                             bins=bins[obs.name])}
            for obs in exp.observables_x}


def reco_statistical_floor(exp: Experiment, split: str, bins: dict,
                           n_trials: int = 100, seed: int = 0) -> dict:
    """Detector-level VLC from finite statistics alone: two random halves of the
    Data compared with each other (variance halved for full samples)."""
    data = exp.subset("data", split)
    rng = np.random.default_rng(seed)
    out = {}
    for obs in exp.observables_x:
        values, weights = obs(data.x_phys), data.w
        n = len(values)
        vlc = []
        for _ in range(n_trials):
            perm = rng.permutation(n)
            a, b = perm[: n // 2], perm[n // 2:]
            vlc.append(vlc_divergence(values[a], values[b], weights_p=weights[a],
                                      weights_q=weights[b], bins=bins[obs.name]))
        out[obs.name] = {"vlc": float(np.mean(vlc)) / 2}
    return out


def reco_summary_table(bundles: list[ResultBundle], exp: Experiment,
                       baseline: dict, floor: dict) -> str:
    """Mean +- standard error over runs of the detector-level VLC, one column per
    reco closure plot."""
    names = [obs.name for obs in exp.observables_x]
    header = f"{'method':<22}" + "".join(f"{name + ' VLC x1e3':>26}" for name in names)
    lines = ["", "Detector level: reweighted Simulation vs Data, binned as in the "
                 "reco closure plots",
             "-" * len(header), header, "-" * len(header)]
    lines.append(f"{'statistical floor':<22}"
                 + "".join(f"{floor[n]['vlc'] * 1e3:>26.3f}" for n in names))
    lines.append(f"{'no reweighting':<22}"
                 + "".join(f"{baseline[n]['vlc'] * 1e3:>26.3f}" for n in names))
    for bundle in bundles:
        m = bundle.reco_metrics
        if not m:
            continue
        lines.append(f"{bundle.label:<22}" + "".join(
            f"{m[n]['vlc']['mean'] * 1e3:>16.3f} +-{m[n]['vlc']['stderr'] * 1e3:>8.3f}"
            for n in names))
    lines.append("-" * len(header))
    return "\n".join(lines)


def write_reco_csv(bundles: list[ResultBundle], exp: Experiment, baseline: dict,
                   floor: dict, path: Path) -> None:
    columns = ["method", "profile", "observable", "n_runs", "vlc_mean", "vlc_std",
               "vlc_stderr", "vlc_per_run"]
    rows = [",".join(columns)]
    for obs in exp.observables_x:
        rows.append(f"statistical_floor,,{obs.name},,{floor[obs.name]['vlc']},,,")
        rows.append(f"no_reweighting,,{obs.name},,{baseline[obs.name]['vlc']},,,")
    for bundle in bundles:
        for obs_name, m in bundle.reco_metrics.items():
            per_run = ";".join(str(v) for v in bundle.reco_per_run[obs_name]["vlc"])
            rows.append(",".join(str(v) for v in [
                bundle.key, int(bundle.profile), obs_name, m["vlc"]["n"],
                m["vlc"]["mean"], m["vlc"]["std"], m["vlc"]["stderr"], per_run]))
    path.write_text("\n".join(rows) + "\n")


def summary_table(bundles: list[ResultBundle], exp: Experiment,
                  baseline: dict, floor: dict) -> str:
    """Mean +- standard error over runs of the truth-level metrics."""
    obs_name = exp.observables_z[0].name
    header = (f"{'method':<22}{'VLC x1e3':>18}{'chi2/bin x1e3':>18}"
              f"{'W1':>12}{'ESS':>7}{'theta':>18}{'s/run':>9}")
    lines = ["", f"Truth observable: {obs_name}   (true nuisance = "
                 f"{exp.nuisance.true_value})",
             "-" * len(header), header, "-" * len(header)]
    ref = floor[obs_name]
    lines.append(f"{'statistical floor':<22}{ref['vlc'] * 1e3:>18.3f}"
                 f"{ref['chi2'] * 1e3:>18.3f}{'-':>12}{'-':>7}{'-':>18}{'-':>9}")
    base = baseline[obs_name]
    lines.append(f"{'no reweighting':<22}{base['vlc'] * 1e3:>18.3f}"
                 f"{base['chi2'] * 1e3:>18.3f}{base['wasserstein']:>12.5f}"
                 f"{1.0:>7.2f}{'-':>18}{'-':>9}")
    for bundle in bundles:
        m = bundle.metrics.get(obs_name, {})
        if not m:
            continue
        theta = bundle.theta_aggregate()
        theta_str = f"{theta['mean']:.3f} +- {theta['std']:.3f}" if theta else "-"
        lines.append(
            f"{bundle.label:<22}"
            f"{m['vlc']['mean'] * 1e3:>10.3f} +-{m['vlc']['stderr'] * 1e3:>6.3f}"
            f"{m['chi2']['mean'] * 1e3:>10.3f} +-{m['chi2']['stderr'] * 1e3:>6.3f}"
            f"{m['wasserstein']['mean']:>12.5f}{m['weight_ess']['mean']:>7.2f}"
            f"{theta_str:>18}{bundle.seconds()['mean']:>9.1f}")
    lines.append("-" * len(header))
    return "\n".join(lines)


def write_csv(bundles: list[ResultBundle], path: Path) -> None:
    columns = ["method", "profile", "observable", "n_runs", "vlc_mean", "vlc_std",
               "vlc_stderr", "chi2_mean", "chi2_std", "wasserstein_mean",
               "weight_ess_mean", "theta_mean", "theta_std", "seconds_mean"]
    rows = [",".join(columns)]
    for bundle in bundles:
        theta = bundle.theta_aggregate()
        for obs_name, m in bundle.metrics.items():
            rows.append(",".join(str(v) for v in [
                bundle.key, int(bundle.profile), obs_name, m["vlc"]["n"],
                m["vlc"]["mean"], m["vlc"]["std"], m["vlc"]["stderr"],
                m["chi2"]["mean"], m["chi2"]["std"], m["wasserstein"]["mean"],
                m["weight_ess"]["mean"],
                theta["mean"] if theta else "", theta["std"] if theta else "",
                bundle.seconds()["mean"]]))
    path.write_text("\n".join(rows) + "\n")


def write_json(bundles: list[ResultBundle], exp: Experiment, path: Path,
               extra: Optional[dict] = None) -> None:
    payload = {
        "experiment": exp.name,
        "nuisance": {"nominal": exp.nuisance.nominal,
                     "true_value": exp.nuisance.true_value,
                     "init": exp.nuisance.init,
                     "search_range": list(exp.nuisance.search_range)},
        "methods": {b.key: {"label": b.label, "profile": b.profile,
                            "metrics": b.metrics, "per_run": b.per_run,
                            "reco_metrics": b.reco_metrics,
                            "reco_per_run": b.reco_per_run,
                            "theta": b.theta_aggregate(), "theta_per_run": b.thetas,
                            "theta_history": [r.theta_history for r in b.runs],
                            "seconds": b.seconds(),
                            "diagnostics": [r.diagnostics for r in b.runs]}
                    for b in bundles},
    }
    payload.update(extra or {})
    path.write_text(json.dumps(payload, indent=2, default=_json_default))


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save_weights(bundles: list[ResultBundle], path: Path) -> None:
    """Per-run particle-level log weights, so the plots can be remade."""
    payload = {b.key: {"logw": np.stack([r.logw_truth for r in b.runs]),
                       "theta": [r.theta for r in b.runs],
                       "theta_history": [r.theta_history for r in b.runs],
                       "seconds": [r.seconds for r in b.runs]}
               for b in bundles}
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def save_variants(bundles: list[ResultBundle], path: Path) -> None:
    """Per-candidate log weights of the runs that exported them (Profile
    OmniFold: one per start); nothing is written when none did."""
    payload = {b.key: [r.variants for r in b.runs] for b in bundles
               if any(r.variants for r in b.runs)}
    if payload:
        with open(path, "wb") as handle:
            pickle.dump(payload, handle)


def load_weights(path: Path) -> list[ResultBundle]:
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    bundles = []
    for key, blob in payload.items():
        bundle = ResultBundle.for_method(key)
        logw = np.asarray(blob["logw"])
        for i in range(len(logw)):
            bundle.runs.append(MethodResult(logw_truth=logw[i], theta=blob["theta"][i],
                                            theta_history=blob["theta_history"][i] or [],
                                            seconds=blob["seconds"][i]))
        bundles.append(bundle)
    return bundles
