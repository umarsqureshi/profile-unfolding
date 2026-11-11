# Unfolding via Reweighting without Iterating in the Presence of Nuisance Parameters

This is the official repository accompanying the paper *Unfolding via Reweighting without
Iterating in the Presence of Nuisance Parameters*. It contains all data and code needed to reproduce the two numerical experiments in the paper: the
two-channel Gaussian example and the CMS Open Data dijet example.

Six methods are run on one shared experiment, one shared response ratio and one shared evaluation:

| key                | method           | nuisance |
|--------------------|------------------|----------|
| `ran`              | RAN              | fixed at θ̄ |
| `profile_ran`      | Profile RAN      | profiled |
| `omnifold`         | OmniFold         | fixed at θ̄ |
| `profile_omnifold` | Profile OmniFold | profiled |
| `aussie`           | AUSSIE           | fixed at θ̄ |
| `profile_aussie`   | Profile AUSSIE   | profiled |

All profiled methods update θ with the same grid search,
which maximises `E_data[log w]`. 

## Installation

Python 3.10 or later and a CUDA GPU are recommended.

```bash
git clone https://github.com/umarsqureshi/profile-unfolding.git
cd profile-unfolding
pip install -r requirements.txt
```

`energyflow` is only needed to download the CMS data.

## Samples

**Gaussian.** Nothing to download: all of the 2M events are generated from the
seed when a run starts. `X ~ N(0, 1)`, `Y1 = X + Z1`, `Y2 = X + θ Z2`. The pool
is split into disjoint Simulation (θ̄ = 1) and Data (θ = 1.5) halves, and the
Data carry the weight `exp(0.8 X)`, so their particle-level spectrum is
`N(0.8, 1)`.

**CMS Open Data.** Download the 78 files of the `SIM600_Jet300_pT375-infGeV`
simulation (about 18 GB, from Zenodo through `energyflow`) and build the dijet
cache:

```bash
python download_cms.py
```

The files go to `data/cms/` (set `PROFILE_UNFOLDING_CMS_DIR` to put them
elsewhere), and the selected jets are cached in
`data/cms/jets_a78_pt500-1000_eta2.4_q2.npz` (about 100 MB). Building the cache
needs about 25 GB of RAM, but only once; an interrupted download resumes when
the command is repeated. For a quick test with one file:

```bash
python download_cms.py --n-files 1
python run.py --config configs/cms.yaml --runs 1 --set experiment.n_files=1
```

## Running

```bash
python run.py --config configs/gaussian.yaml     # writes runs/gaussian/
python run.py --config configs/cms.yaml          # writes runs/cms/
```

Each command builds the experiment and the w-function, trains every method for
5 independent runs (seeds 42, 1042, ...), evaluates them on the test split and
makes the plots. For CMS, the w-function (10 pairs of classifiers) is trained
first, in about 10 minutes on a GPU, and saved as `w_function.pt`.

Useful options:

```
--methods ran profile_ran ...   run a subset of the methods
--runs N                        independent runs per method
--load-w PATH                   reuse a saved w-function
--out-dir DIR                   output directory (default runs/<config name>)
--set key.path=value ...        override any config value
```

The methods can be run as separate jobs and combined afterwards. Each method
seeds itself, so the result does not depend on what else runs in the same
job. The one exception is the AUSSIE pair, which shares one classifier per run:
keep `aussie` and `profile_aussie` in the same job. For CMS:

```bash
python run.py --config configs/cms.yaml --methods ran --out-dir runs/cms_ran
python run.py --config configs/cms.yaml --out-dir runs/cms_rest \
    --methods profile_ran omnifold profile_omnifold aussie profile_aussie
python plot.py runs/cms_ran runs/cms_rest --out-dir runs/cms
```

## Outputs and plots

Every run directory contains

- `summary.txt`, `summary.csv`: test-split VLC divergence (×10³), χ²/bin, W1,
  effective sample size and fitted θ for each method, as mean ± standard error
  over the runs, next to the statistical floor and the unweighted Simulation;
- `results.json`: the same per run, plus the θ trajectories and the config;
- `weights.pkl`: the particle-level weights of every run; `w_function.pt`;
- the figures, as PDF and PNG, all normalized densities. Bands combine the
  spread over runs and the statistical uncertainty:
  - `truth_comparison_<obs>`: unfolded particle-level spectra, with
    Profiled/Truth and Unprofiled/Truth ratio panels;
  - `reco_closure_<obs>`: the reweighted Simulation against the Data for each
    detector-level observable, with Profiled/Data and Unprofiled/Data panels;
  - `theta_convergence`: θ during training for the profiled methods;
  - `w_diagnostic` (one PDF page and one PNG per θ_true): whether w(θ_true)
    reweights the Simulation to the Data at θ_true. Each page simulates the Data
    at its θ_true and compares them with the unweighted Simulation and with the
    Simulation carrying the true truth weights ν*, folded with the true response
    at θ_true and with the learned w(θ_true) (`w_on`).
    Set the θ_true values with `plot.w_diagnostic_thetas` (default: four across
    the search range, including the configured true value);
    `plot.w_diagnostic: false` skips it.

The observables are `x_truth`, `y1`, `y2` for the Gaussian and `pt_sum_gen`,
`pt_sum_cor`, `pt_diff_cor` for CMS. Ratio ranges and the plotted Y2 range are
set in the `plot:` block of each config.

To remake the summary and plots from saved runs without retraining:

```bash
python plot.py runs/gaussian
```

## Variations

```bash
# CMS at another true nuisance value
python run.py --config configs/cms.yaml --set experiment.nuisance.true_value=1.3
# below 1, extend the search grid at the same spacing
python run.py --config configs/cms.yaml --set experiment.nuisance.true_value=0.8 \
    'experiment.nuisance.search_range=[0.5172413793103448,2.0]' experiment.nuisance.grid_points=44

# Profile AUSSIE with theta trained by gradient descent instead of the grid
python run.py --config configs/gaussian.yaml --methods aussie profile_aussie \
    --set method_defaults.aussie.theta_mode=gradient

# a different initial nuisance value for the profiled methods
python run.py --config configs/gaussian.yaml --set method_defaults.ran.theta_init=1.6 \
    method_defaults.omnifold.theta_init=1.6 method_defaults.aussie.theta_init=1.6

# learn w with one classifier per ensemble member
python run.py --config configs/cms.yaml --set wfunction.topology=single_bce

# the Simulation drawn per event from the prior m ~ U(train_range)
# (nuisance.sim_prior), so that w = p(x | z, theta) / p_prior(x | z) stays
# bounded; single_bce only. The unprofiled methods come from a run at the
# nominal value with the same seed:
python run.py --config configs/cms_prior.yaml --out-dir runs/cms_prior
python run.py --config configs/cms_prior.yaml --set experiment.nuisance.sim_prior=false \
    --methods ran omnifold aussie --out-dir runs/cms_nominal
python plot.py runs/cms_nominal runs/cms_prior --out-dir runs/cms_combined
```

## Layout

```
configs/            gaussian.yaml, cms.yaml, cms_prior.yaml
run.py              train, evaluate and plot
plot.py             re-evaluate and replot saved runs
download_cms.py     CMS Open Data download and cache
profile_unfolding/
  data/             experiments (gaussian.py, cms.py) and the shared container
  wfunctions/       analytic Gaussian w, learned single- and dual-classifier w, theta grid
  methods/          ran.py, omnifold.py, aussie.py
  theta.py          the shared nuisance estimator
  metrics.py, results.py, plotting.py, nets.py, training.py, config.py
```
