#!/usr/bin/env python
"""Download the CMS Open Data simulation and build the dijet cache.

    python download_cms.py                       # all 78 files, as configs/cms.yaml
    python download_cms.py --n-files 1           # one file, for a quick test

The MOD files of SIM600_Jet300_pT375-infGeV are fetched from Zenodo by
energyflow into the cache directory (data/cms by default, or
$PROFILE_UNFOLDING_CMS_DIR), then the jets passing the cuts are stored in a
single .npz that the experiment loads. Interrupted downloads resume when the
script is run again.
"""

from __future__ import annotations

import argparse

from profile_unfolding.config import load_config
from profile_unfolding.data.cms import load_jets, resolve_cache_dir


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/cms.yaml")
    p.add_argument("--n-files", type=int, default=None,
                   help="number of MOD files (default: experiment.n_files)")
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args()

    exp_cfg = load_config(args.config).experiment
    cache_dir = resolve_cache_dir(args.cache_dir or exp_cfg.get("cache_dir", None))
    n_files = int(args.n_files or exp_cfg.n_files)
    print(f"cache: {cache_dir}\nfiles: {n_files}")
    jet_gen, _ = load_jets(cache_dir=cache_dir, n_files=n_files,
                           pt_lower=float(exp_cfg.pt_lower),
                           pt_upper=float(exp_cfg.pt_upper), eta=float(exp_cfg.eta),
                           quality=int(exp_cfg.quality))
    print(f"{len(jet_gen)} events with at least two jets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
