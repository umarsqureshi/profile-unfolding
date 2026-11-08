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
from profile_unfolding.metrics import aggregate, evaluate_truth, weight_summary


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
