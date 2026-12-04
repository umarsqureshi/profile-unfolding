#!/usr/bin/env python
"""Run the unfolding methods on one experiment, evaluate them and make the plots.

    python run.py --config configs/gaussian.yaml
    python run.py --config configs/cms.yaml --methods profile_ran --runs 3
    python run.py --config configs/cms.yaml --load-w runs/cms/w_function.pt

The experiment, the w-function and the theta profiler are built once and shared
by every method.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from profile_unfolding import plotting, results
from profile_unfolding.config import load_config
from profile_unfolding.data import build_experiment
from profile_unfolding.methods import METHODS, RunContext, build_method
from profile_unfolding.results import ResultBundle
from profile_unfolding.theta import ThetaProfiler
from profile_unfolding.training import seed_everything
from profile_unfolding.wfunctions import build_w_grid, load_wfunction, make_wfunction


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--methods", nargs="+", default=None,
                   help=f"subset of {', '.join(METHODS)} (default: from the config)")
    p.add_argument("--runs", type=int, default=None, help="independent runs per method")
    p.add_argument("--first-run", type=int, default=None,
                   help="index of the first run (seed + 1000 * index), to split the runs "
                        "over several jobs; plot.py merges the run directories")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, help="auto, cpu, cuda, cuda:1, ...")
    p.add_argument("--out-dir", default=None, help="default: runs/<config name>")
    p.add_argument("--load-w", default=None, help="reuse a saved w-function")
    p.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[],
                   metavar="KEY=VALUE", help="dotted config overrides")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def resolve_device(spec) -> torch.device:
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    for path, value in (("run.n_runs", args.runs), ("run.first_run", args.first_run),
                        ("run.seed", args.seed),
                        ("run.device", args.device), ("wfunction.load", args.load_w),
                        ("run.methods", args.methods)):
        if value is not None:
            cfg.set_path(path, value)

    verbose = not args.quiet
    device = resolve_device(cfg.run.get("device", "auto"))
    seed = int(cfg.run.seed)
    n_runs = int(cfg.run.n_runs)
    first_run = int(cfg.run.get("first_run", 0) or 0)
    split = cfg.run.eval_split
    method_keys = list(cfg.run.methods)
    out_dir = Path(args.out_dir or Path("runs") / Path(args.config).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(str(out_dir / "config.yaml"))
    print(f"experiment={cfg.experiment.name} device={device} runs={n_runs} "
          f"seed={seed}\nmethods: {', '.join(method_keys)}\noutput: {out_dir}")

    seed_everything(seed)
    exp = build_experiment(cfg.experiment, seed=seed, verbose=verbose)
    print(exp.describe())

    wfunc = wgrid = profiler = None
    if any(METHODS[key].profile for key in method_keys):
        w_cfg = cfg.wfunction
        if w_cfg.get("load", None):
            print(f"\n>>> loading the w-function from {w_cfg.load}")
            wfunc = load_wfunction(w_cfg, w_cfg.load, exp, device)
        else:
            print(f"\n>>> building the w-function ({w_cfg.topology})")
            wfunc = make_wfunction(w_cfg, exp, device, seed=seed, verbose=verbose)
            wfunc.save(str(out_dir / "w_function.pt"))
        print("\n>>> evaluating the w-function on the theta grid")
        wgrid = build_w_grid(wfunc, exp, exp.nuisance.grid,
                             winsorize_pct=w_cfg.get("winsorize_pct", 99.0),
                             verbose=verbose)
        theta_cfg = cfg.get("theta", {})
        profiler = ThetaProfiler(
            grid=wgrid, data_weights=exp.data.w,
            penalty_center=theta_cfg.get("penalty_center", None),
            penalty_sigma=float(theta_cfg.get("penalty_sigma", 1.0)),
            data_idx=exp.split_idx("data", theta_cfg.get("split", "fit")))
        print(profiler.scan_table())

    bundles = {key: ResultBundle.for_method(key) for key in method_keys}
    t_start = time.time()
    last_run = first_run + n_runs
    for run_index in range(first_run, last_run):
        print(f"\n{'=' * 70}\n>>> run {run_index + 1}/{last_run}\n{'=' * 70}")
        ctx = RunContext(exp=exp, device=device, seed=seed + 1000 * run_index,
                         run_index=run_index, wfunc=wfunc, wgrid=wgrid,
                         profiler=profiler, verbose=verbose)
        for key in method_keys:
            method = build_method(key, cfg)
            print(f"\n--- {method.label} (run {run_index + 1}/{last_run}) ---")
            result = method.fit(ctx)
            bundles[key].runs.append(result)
            msg = f"    done in {result.seconds:.1f}s"
            print(msg + (f" | theta={result.theta:.4f}" if result.theta is not None else ""))
    print(f"\nall methods finished in {time.time() - t_start:.1f}s")

    ordered = [bundles[key] for key in method_keys]
    bins = results.shared_bins(exp, split, int(cfg.run.n_bins))
    for bundle in ordered:
        results.evaluate_bundle(bundle, exp, split, bins)
    baseline = results.baseline_metrics(exp, split, bins)
    floor = results.statistical_floor(exp, split, bins)
    table = results.summary_table(ordered, exp, baseline, floor)
    print(table)
    (out_dir / "summary.txt").write_text(table + "\n")
    results.write_csv(ordered, out_dir / "summary.csv")

    wgrids = {b.label: wgrid for b in ordered if b.profile}
    reco_bins = results.reco_bins(exp, split, int(cfg.run.n_bins),
                                  results.reco_xlims(cfg.get("plot", {})))
    for bundle in ordered:
        results.evaluate_reco(bundle, exp, split, reco_bins, wgrids.get(bundle.label))
    reco_baseline = results.reco_baseline(exp, split, reco_bins)
    reco_floor = results.reco_statistical_floor(exp, split, reco_bins)
    reco_table = results.reco_summary_table(ordered, exp, reco_baseline, reco_floor)
    print(reco_table)
    (out_dir / "summary_reco.txt").write_text(reco_table + "\n")
    results.write_reco_csv(ordered, exp, reco_baseline, reco_floor,
                           out_dir / "summary_reco.csv")

    results.write_json(ordered, exp, out_dir / "results.json",
                       extra={"baseline": baseline, "statistical_floor": floor,
                              "reco_baseline": reco_baseline,
                              "reco_statistical_floor": reco_floor,
                              "config": cfg.to_dict()})
    results.save_weights(ordered, out_dir / "weights.pkl")
    results.save_variants(ordered, out_dir / "variants.pkl")

    if not args.no_plots:
        print("\n>>> plotting")
        plotting.plot_all(exp, ordered, bins, wgrids, out_dir, cfg.get("plot", {}),
                          split=split, wfuncs={"w": (wfunc, exp)} if wfunc is not None else None)
    print(f"\noutputs written to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
