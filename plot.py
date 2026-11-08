#!/usr/bin/env python
"""Remake the summary and plots from finished runs, without retraining.

    python plot.py runs/gaussian
    python plot.py runs/cms_ran runs/cms_profiled --out-dir runs/cms_all

Several run directories of the same experiment (same config `experiment`
block and seed) can be combined, e.g. when the methods were run in separate
jobs; their methods are evaluated and drawn together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from profile_unfolding import plotting, results
from profile_unfolding.config import load_config
from profile_unfolding.data import build_experiment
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
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.out_dir is None and len(args.run_dirs) > 1:
        raise SystemExit("--out-dir is required when combining several runs")
    out_dir = args.out_dir or args.run_dirs[0]

    cfgs = [load_config(str(d / "config.yaml")) for d in args.run_dirs]
    cfg = cfgs[0]
    for run_dir, other in zip(args.run_dirs[1:], cfgs[1:]):
        if (other.to_dict()["experiment"] != cfg.to_dict()["experiment"]
                or int(other.run.seed) != int(cfg.run.seed)):
            raise SystemExit(f"{run_dir} uses a different experiment or seed "
                             f"than {args.run_dirs[0]}")

    bundles, sources = {}, {}
    for run_dir, run_cfg in zip(args.run_dirs, cfgs):
        for bundle in results.load_weights(run_dir / "weights.pkl"):
            if bundle.key in bundles:
                raise SystemExit(f"method '{bundle.key}' is in more than one run")
            bundles[bundle.key] = bundle
            sources[bundle.key] = (run_dir, run_cfg)
    keys = args.methods or list(bundles)
    missing = [k for k in keys if k not in bundles]
    if missing:
        raise SystemExit(f"not in the runs: {', '.join(missing)}")
    ordered = [bundles[k] for k in keys]

    seed = int(cfg.run.seed)
    split = cfg.run.eval_split
    exp = build_experiment(cfg.experiment, seed=seed)

    # each profiled method is folded with the w-function its own run used
    device = torch.device(args.device)
    wgrids, cache = {}, {}
    for bundle in ordered:
        if not bundle.profile:
            continue
        run_dir, run_cfg = sources[bundle.key]
        w_path = Path(run_cfg.wfunction.get("load", None) or run_dir / "w_function.pt")
        thetas = np.array(sorted({float(r.theta) for r in bundle.runs}))
        key = (w_path.resolve(), tuple(thetas))
        if key not in cache:
            wfunc = load_wfunction(run_cfg.wfunction, str(w_path), exp, device)
            cache[key] = build_w_grid(
                wfunc, exp, thetas, with_data=False, verbose=False,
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
    plotting.plot_all(exp, ordered, bins, wgrids, out_dir, cfg.get("plot", {}),
                      split=split)
    print(f"\nwritten to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
