# Simultaneous Parameter Estimation and Unbinned Unfolding without Iterating

This is the official repository accompanying the paper *Simultaneous Parameter
Estimation and Unbinned Unfolding without Iterating*. It contains all data and code
needed to reproduce the two numerical experiments in the paper: the two-channel
Gaussian example and the CMS Open Data dijet example.

Six methods are run on one experiment, one response ratio w(z, x, θ) and one
evaluation:

| Key                | Method           | Nuisance Parameter θ |
|--------------------|------------------|----------------------|
| `ran`              | RAN              | fixed at θ̄ |
| `profile_ran`      | Profile RAN      | trained with the generator, then fixed at its average |
| `omnifold`         | OmniFold         | fixed at θ̄ |
| `profile_omnifold` | Profile OmniFold | EM M-step on a grid, several starts |
| `aussie`           | AUSSIE           | fixed at θ̄ |
| `profile_aussie`   | Profile AUSSIE   | trained jointly with the unfolder |

The profiled methods update θ as follows. None of them uses the Data at particle level.

- **Profile RAN.** θ is a parameter trained by Adam through the adversarial term,
  using the differentiable w; the weight penalties see w detached. After a search
  phase, θ is fixed at the average of its values over the later part of that
  phase. w is then evaluated there for every Simulation event, and the
  remaining epochs train the generator and the critic with these fixed weights.
  The checkpoint selection starts at the freeze, and θ̂ is the fixed value.
- **Profile OmniFold.** This is the original recipe (Zhu et al., arXiv:2302.05390 and
  arXiv:2512.07074). After each iteration, θ maximizes
  Σᵢ aᵢ log w(zᵢ, xᵢ, θ) / Σᵢ aᵢ over a grid, with aᵢ the pull weights times
  w(θₙ) times the sample weight. The fit is run from several starting values,
  and the start whose final step-1 classifier is closest to chance is kept
  (goodness of fit V = 1 − 2 |accuracy − 0.5|).
- **Profile AUSSIE.** θ is trained by plain SGD together with the unfolder, using
  the differentiable w, and θ̂ is its value at the selected epoch.

## Installation

Python 3.10 or later and a CUDA GPU are recommended.

```bash
git clone https://github.com/umarsqureshi/profile-unfolding.git
cd profile-unfolding
pip install -r requirements.txt
```

`energyflow` is only needed to download the CMS data.

## Samples

**Gaussian.** There is nothing to download. All 2M events are generated from the
seed when a run starts: `X ~ N(0, 1)`, `Y1 = X + Z1`, `Y2 = X + θ Z2`. The pool
is split into disjoint Simulation (θ̄ = 1) and Data (θ = 1.5) halves, and the
Data carry the weight `exp(0.8 X)`, so their particle-level spectrum is
`N(0.8, 1)`. The response ratio w is analytic.

**CMS Open Data.** Download the 78 files of the `SIM600_Jet300_pT375-infGeV`
simulation (about 18 GB, from Zenodo through `energyflow`) and build the dijet
cache:

```bash
python download_cms.py
```

The files go to `data/cms/` (set `PROFILE_UNFOLDING_CMS_DIR` to put them
elsewhere), and the selected jets are cached in
`data/cms/jets_a78_pt500-1000_eta2.4_q2.npz` (about 100 MB). Building the cache
needs about 25 GB of RAM, but only once. An interrupted download resumes when
the command is repeated. For a quick test with one file:

```bash
python download_cms.py --n-files 1
python run.py --config configs/cms.yaml --runs 1 --set experiment.n_files=1
```

## Running

```bash
python run.py --config configs/gaussian.yaml     # writes runs/gaussian/
```

This builds the experiment and the analytic w, then trains all six methods for 5
independent runs (seeds 42, 1042, ...). It evaluates them on the test split and
makes the plots. Per run on an A100 GPU: Profile RAN takes about 45 minutes
(620 epochs), RAN about 40, and the other methods a few minutes each.

For CMS, the profiled methods use a Simulation whose m is drawn per event from
the prior U(1.0, 2.3), so that the learned w = p(x | z, θ) / p_prior(x | z)
stays bounded over the search range. The unprofiled methods use the nominal
Simulation (m = 1). The two are run separately, with the same seeds, and combined:

```bash
python run.py --config configs/cms.yaml --out-dir runs/cms_profiled
python run.py --config configs/cms.yaml --set experiment.nuisance.sim_prior=false \
    --methods ran omnifold aussie --out-dir runs/cms_nominal
python plot.py runs/cms_nominal runs/cms_profiled --out-dir runs/cms \
    --methods ran profile_ran omnifold profile_omnifold aussie profile_aussie
```

The first command trains the w-function and saves it as `w_function.pt`. This
takes about 15 minutes on a GPU: 10 classifiers, each separating detector
events at response θ from the Simulation, on the same truth events. It then runs
Profile RAN, Profile OmniFold and Profile AUSSIE, which take about 32, 11 and 4
minutes per run. In the second command, RAN takes about 2 hours per run;
OmniFold and AUSSIE take a few minutes.

Useful options:

```
--methods ran profile_ran ...   run a subset of the methods
--runs N                        independent runs per method
--first-run K                   start at run K (seed + 1000 K), to split the runs over jobs
--seed S                        the dataset realization and the base of the run seeds
--load-w PATH                   reuse a saved w-function
--out-dir DIR                   output directory (default runs/<config name>)
--set key.path=value ...        override any config value
```

Each method seeds itself, so its result does not depend on what else runs in
the same job. The methods and the runs can therefore be split over jobs and
combined afterwards; plot.py merges run directories in run order. For example,
the CMS RAN with one run per job:

```bash
for k in 0 1 2 3 4; do
  python run.py --config configs/cms.yaml --set experiment.nuisance.sim_prior=false \
      --methods ran --runs 1 --first-run $k --out-dir runs/cms_ran_r$k
done
python run.py --config configs/cms.yaml --set experiment.nuisance.sim_prior=false \
    --methods omnifold aussie --out-dir runs/cms_nominal_rest
python plot.py runs/cms_ran_r{0,1,2,3,4} runs/cms_nominal_rest runs/cms_profiled --out-dir runs/cms \
    --methods ran profile_ran omnifold profile_omnifold aussie profile_aussie
```

The paper's tables average 25 runs: 5 dataset realizations (`--seed 42, 142,
242, 342, 442`) with 5 runs each (`--first-run 0 ... 4`, so run k of seed S
uses seed S + 1000 k). For CMS, the w-function is trained once per realization
(any profiled job saves it as `w_function.pt`), and every profiled run of the
paper loaded it with `--load-w`. A w used in the same process that trained it
gives slightly different numbers from the same w loaded.

## Outputs and plots

Every run directory contains

- `summary.txt`, `summary.csv`: test-split VLC divergence (×10³), χ²/bin, W1,
  effective sample size and fitted θ for each method, as mean ± standard error
  over the runs, next to the statistical floor and the unweighted Simulation;
- `summary_reco.txt`, `summary_reco.csv`: the detector-level VLC divergence
  between the reweighted Simulation and the Data for each detector-level
  observable, binned as in the `reco_closure` figures, with w at each run's θ̂;
- `results.json`: the same per run, plus the θ trajectories and the config;
- `weights.pkl`: the particle-level weights of every run; `w_function.pt`;
- `variants.pkl`: for Profile OmniFold, the weights from every start;
- the figures, as PDF and PNG, all normalized densities. The bands combine the
  spread over runs and the statistical uncertainty:
  - `truth_comparison_<obs>`: unfolded particle-level spectra, with
    Profiled/Truth and Unprofiled/Truth ratio panels; plot.py also saves the
    plotted histograms as `truth_comparison_<obs>.npz`;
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
`pt_sum_cor`, `pt_diff_cor` for CMS. Ratio ranges, the plotted Y2 range
(`plot.reco_xlims`, which also sets the detector-level binning) and the plotted
range of the truth observable (`plot.truth_xlims`, axis only) are set in the
`plot:` block of each config.

To remake the summary and plots from saved runs without retraining:

```bash
python plot.py runs/gaussian
# another plotted range; plot.* keys only, the metrics follow the run settings
python plot.py runs/cms_nominal runs/cms_profiled --out-dir runs/cms_zoom \
    --set "plot.truth_xlims.pt_sum_gen=[null,1.8]"
```

## Settings

The θ settings of each profiled method are in the `methods:` block of each
config:

- `profile_ran`:
  - `theta_warmup_epochs`: epochs at the initial value;
  - `theta_freeze_epochs`: the length of the search phase;
  - `theta_average_skip_epochs`: the start of the average;
  - `optimizer_theta`;
  - `epochs`: the total, including the fixed phase.
- `profile_omnifold`:
  - `grid` (`search_range`, `points`): the M-step grid;
  - `theta_init_list`: the starts.
- `profile_aussie`: `optimizer_theta` (in `method_defaults.aussie`).

`experiment.nuisance.search_range` bounds θ for the gradient methods. On CMS,
Profile AUSSIE's per-epoch detector-level score takes w at the nearest of the
`grid_points` values in that range.

```bash
# CMS at another true nuisance value; the w-function is learned on the
# Simulation alone, so it can be reused
python run.py --config configs/cms.yaml --set experiment.nuisance.true_value=1.3 \
    --load-w runs/cms_profiled/w_function.pt --out-dir runs/cms_profiled_1.3
python run.py --config configs/cms.yaml --methods ran omnifold aussie \
    --set experiment.nuisance.true_value=1.3 experiment.nuisance.sim_prior=false \
    --out-dir runs/cms_nominal_1.3

# a different initial nuisance value for the profiled methods
python run.py --config configs/gaussian.yaml --methods profile_ran profile_omnifold profile_aussie \
    --set methods.profile_ran.theta_init=1.6 methods.profile_aussie.theta_init=1.6 \
    "methods.profile_omnifold.theta_init_list=[1.6]"
```

## Layout

```
configs/            gaussian.yaml, cms.yaml
run.py              train, evaluate and plot
plot.py             re-evaluate and replot saved runs
download_cms.py     CMS Open Data download and cache
profile_unfolding/
  data/             experiments (gaussian.py, cms.py) and the shared container
  wfunctions/       the analytic Gaussian w, the learned single-classifier w, w on theta grids
  methods/          ran.py, omnifold.py, aussie.py
  theta.py          the M-step of Profile OmniFold
  metrics.py, results.py, plotting.py, nets.py, training.py, config.py
```
