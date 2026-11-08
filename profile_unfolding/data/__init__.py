from profile_unfolding.data.base import Experiment, Nuisance, Observable, Sample


def build_experiment(cfg, seed: int = 42, verbose: bool = True) -> Experiment:
    from profile_unfolding.data import cms, gaussian

    builders = {"gaussian": gaussian.build, "cms": cms.build}
    if cfg.name not in builders:
        raise KeyError(f"Unknown experiment '{cfg.name}'. Available: {sorted(builders)}")
    return builders[cfg.name](cfg, seed=seed, verbose=verbose)


__all__ = ["Experiment", "Nuisance", "Observable", "Sample", "build_experiment"]
