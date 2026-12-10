#!/usr/bin/env python
"""Remake the summary and plots from finished runs, without retraining.

    python plot.py runs/gaussian
    python plot.py runs/cms_ran runs/cms_profiled --out-dir runs/cms_all
    python plot.py runs/cms --out-dir runs/cms_zoom --set "plot.truth_xlims.pt_sum_gen=[null,1.6]"

Several run directories of the same experiment (same config `experiment`
block and seed) can be combined, e.g. when the methods were run in separate
jobs; their methods are evaluated and drawn together. The runs may differ in
`nuisance.sim_prior` and `train_range`: the events are the same, and each
method is folded with the Simulation of its own run. A method whose runs were
split over jobs with `run.py --first-run` is merged back in run order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from profile_unfolding import plotting, results
from profile_unfolding.config import load_config, parse_override
from profile_unfolding.data import build_experiment
from profile_unfolding.methods import METHODS, method_config
from profile_unfolding.wfunctions import build_w_grid, load_wfunction


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--methods", nargs="+", default=None,
                   help="methods to keep, in legend order (default: all)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: the (single) run directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[],
                   metavar="plot.KEY=VALUE",
                   help="override the plot block of the first run directory's config")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.out_dir is None and len(args.run_dirs) > 1:
        raise SystemExit("--out-dir is required when combining several runs")
    out_dir = args.out_dir or args.run_dirs[0]

    def experiment_key(run_cfg):
        # the Simulation prior and the theta grid settings do not change the events
        block = run_cfg.to_dict()["experiment"]
        for name in ("sim_prior", "train_range", "search_range", "grid_points",
                     "include_anchors", "init"):
            block["nuisance"].pop(name, None)
        return block

    cfgs = [load_config(str(d / "config.yaml")) for d in args.run_dirs]
    cfg = cfgs[0]
    for run_dir, other in zip(args.run_dirs[1:], cfgs[1:]):
        if (experiment_key(other) != experiment_key(cfg)
                or int(other.run.seed) != int(cfg.run.seed)):
            raise SystemExit(f"{run_dir} uses a different experiment or seed "
                             f"than {args.run_dirs[0]}")
    # figures only: the metrics follow the run settings
    for item in args.overrides:
        key, value = parse_override(item)
        if not key.startswith("plot."):
            raise SystemExit(f"--set takes plot.* keys only, not '{key}'")
        cfg.set_path(key, value)

    bundles, sources, parts = {}, {}, {}
    for run_dir, run_cfg in zip(args.run_dirs, cfgs):
        first_run = int(run_cfg.run.get("first_run", 0) or 0)
        for bundle in results.load_weights(run_dir / "weights.pkl"):
            span = (first_run, first_run + len(bundle.runs))
            if bundle.key in bundles:
                _check_split(bundle.key, (run_dir, run_cfg), sources[bundle.key],
                             [s for s, _ in parts[bundle.key]], span)
                parts[bundle.key].append((span, bundle.runs))
                continue
            bundles[bundle.key] = bundle
            sources[bundle.key] = (run_dir, run_cfg)
            parts[bundle.key] = [(span, bundle.runs)]
    for key, pieces in parts.items():
        if len(pieces) > 1:
            bundles[key].runs = [run for _, runs in sorted(pieces, key=lambda p: p[0])
                                 for run in runs]
    keys = args.methods or list(bundles)
    missing = [k for k in keys if k not in bundles]
    if missing:
        raise SystemExit(f"not in the runs: {', '.join(missing)}")
    ordered = [bundles[k] for k in keys]

    seed = int(cfg.run.seed)
    split = cfg.run.eval_split
    exps = {}

    def experiment_of(run_cfg):
        nu = run_cfg.experiment.nuisance
        prior = tuple(nu.train_range) if nu.get("sim_prior", False) else None
        if prior not in exps:
            exps[prior] = build_experiment(run_cfg.experiment, seed=seed)
        return exps[prior]

    exp = experiment_of(cfg)
    sims = {b.label: experiment_of(sources[b.key][1]).sim for b in ordered}

    # each profiled method is folded with the w-function its own run used
    device = torch.device(args.device)
    wgrids, cache, wfuncs = {}, {}, {}
    for bundle in ordered:
        if not bundle.profile:
            continue
        run_dir, run_cfg = sources[bundle.key]
        run_exp = experiment_of(run_cfg)
        w_path = Path(run_cfg.wfunction.get("load", None) or run_dir / "w_function.pt")
        thetas = np.array(sorted({float(r.theta) for r in bundle.runs}))
        key = (w_path.resolve(), tuple(thetas))
        if key not in cache:
            wfunc = load_wfunction(run_cfg.wfunction, str(w_path), run_exp, device)
            wfuncs.setdefault(w_path.resolve(), (wfunc, run_exp))
            cache[key] = build_w_grid(
                wfunc, run_exp, thetas, verbose=False,
                winsorize_pct=run_cfg.wfunction.get("winsorize_pct", 99.0))
        wgrids[bundle.label] = cache[key]

    bins = results.shared_bins(exp, split, int(cfg.run.n_bins))
    for bundle in ordered:
        results.evaluate_bundle(bundle, exp, split, bins)
    baseline = results.baseline_metrics(exp, split, bins)
    floor = results.statistical_floor(exp, split, bins)
    table = results.summary_table(ordered, exp, baseline, floor)
    print(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.txt").write_text(table + "\n")
    results.write_csv(ordered, out_dir / "summary.csv")

    reco_bins = results.reco_bins(exp, split, int(cfg.run.n_bins),
                                  results.reco_xlims(cfg.get("plot", {})))
    for bundle in ordered:
        results.evaluate_reco(bundle, exp, split, reco_bins, wgrids.get(bundle.label),
                              sim=sims[bundle.label])
    reco_baseline = results.reco_baseline(exp, split, reco_bins)
    reco_floor = results.reco_statistical_floor(exp, split, reco_bins)
    reco_table = results.reco_summary_table(ordered, exp, reco_baseline, reco_floor)
    print(reco_table)
    (out_dir / "summary_reco.txt").write_text(reco_table + "\n")
    results.write_reco_csv(ordered, exp, reco_baseline, reco_floor,
                           out_dir / "summary_reco.csv")
    # one w diagnostic per w-function, named after the run directory holding it
    plotting.plot_all(exp, ordered, bins, wgrids, out_dir, cfg.get("plot", {}),
                      split=split, wfuncs={path.parent.name: w for path, w in wfuncs.items()},
                      sims=sims)
    print(f"\nwritten to {out_dir}/")
    return 0


def _w_path(run_dir: Path, run_cfg) -> Path:
    return Path(run_cfg.wfunction.get("load", None) or run_dir / "w_function.pt").resolve()


def _check_split(key: str, new, first, spans: list, span: tuple) -> None:
    """A method may appear in several run directories only when they split its
    runs (run.py --first-run): same experiment, method settings and w-function
    (the same file, unless w is analytic), and disjoint run indices."""
    (new_dir, new_cfg), (first_dir, first_cfg) = new, first

    def w_block(run_cfg):
        return {k: v for k, v in run_cfg.wfunction.items() if k != "load"}

    same_w = (w_block(new_cfg) == w_block(first_cfg)
              and (new_cfg.wfunction.topology == "analytic_gaussian"
                   or _w_path(new_dir, new_cfg) == _w_path(first_dir, first_cfg)))
    same = (new_cfg.experiment == first_cfg.experiment
            and method_config(key, new_cfg) == method_config(key, first_cfg)
            and (not METHODS[key].profile or same_w))
    if not same:
        raise SystemExit(f"method '{key}' is in {first_dir} and {new_dir} with different "
                         "settings; only runs split with run.py --first-run can be merged")
    if any(lo < span[1] and span[0] < hi for lo, hi in spans):
        raise SystemExit(f"method '{key}': runs {span[0]}-{span[1] - 1} of {new_dir} "
                         "overlap those of another directory")


if __name__ == "__main__":
    raise SystemExit(main())
