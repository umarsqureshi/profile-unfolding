"""Evaluation metrics, applied identically to every method."""

from __future__ import annotations

import numpy as np


def _binning(values_p: np.ndarray, values_q: np.ndarray, n_bins: int,
             qlims: tuple[float, float]) -> np.ndarray:
    joint = np.concatenate([values_p, values_q])
    lo, hi = np.quantile(joint, qlims)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(joint.min()), float(joint.max()) + 1e-9
    return np.linspace(lo, hi, n_bins + 1)


def normalised_histograms(values_p, values_q, weights_p=None, weights_q=None,
                          n_bins: int = 50, qlims=(0.005, 0.995), bins=None):
    if bins is None:
        bins = _binning(values_p, values_q, n_bins, qlims)
    h_p, _ = np.histogram(values_p, bins=bins, weights=weights_p)
    h_q, _ = np.histogram(values_q, bins=bins, weights=weights_q)
    h_p = h_p.astype(np.float64)
    h_q = h_q.astype(np.float64)
    if h_p.sum() > 0:
        h_p /= h_p.sum()
    if h_q.sum() > 0:
        h_q /= h_q.sum()
    return h_p, h_q, bins


def vlc_histograms(h_p: np.ndarray, h_q: np.ndarray) -> float:
    """Vincze-Le Cam divergence, 0.5 * sum (P - Q)^2 / (P + Q), of normalised histograms."""
    mask = (h_p + h_q) > 0
    return float(0.5 * np.sum((h_p[mask] - h_q[mask]) ** 2
                              / (h_p[mask] + h_q[mask])))


def vlc_divergence(values_p, values_q, weights_p=None, weights_q=None,
                   n_bins: int = 50, qlims=(0.005, 0.995), bins=None) -> float:
    h_p, h_q, _ = normalised_histograms(
        values_p, values_q, weights_p, weights_q, n_bins, qlims, bins)
    return vlc_histograms(h_p, h_q)


def binned_chi2(values_p, values_q, weights_p=None, weights_q=None,
                n_bins: int = 50, qlims=(0.005, 0.995), bins=None) -> float:
    """sum (P - Q)^2 / P over normalised histograms, per bin."""
    h_p, h_q, _ = normalised_histograms(
        values_p, values_q, weights_p, weights_q, n_bins, qlims, bins)
    mask = h_p > 0
    return float(np.sum((h_p[mask] - h_q[mask]) ** 2 / h_p[mask]) / mask.sum())


def wasserstein1(values_p, values_q, weights_p=None, weights_q=None) -> float:
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(values_p, values_q, weights_p, weights_q))


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size as a fraction of the number of events."""
    weights = np.asarray(weights, dtype=np.float64)
    denom = np.sum(weights ** 2)
    if denom <= 0:
        return 0.0
    return float(weights.sum() ** 2 / denom / len(weights))


def weight_summary(weights: np.ndarray) -> dict:
    weights = np.asarray(weights, dtype=np.float64)
    return {
        "weight_mean": float(weights.mean()),
        "weight_std": float(weights.std()),
        "weight_max": float(weights.max()),
        "weight_p99": float(np.percentile(weights, 99)),
        "weight_ess": effective_sample_size(weights),
    }


def evaluate_truth(truth_values, unfolded_values, weights_truth=None,
                   weights_unfolded=None, n_bins: int = 50,
                   qlims=(0.005, 0.995), bins=None) -> dict:
    shared = dict(values_p=truth_values, values_q=unfolded_values,
                  weights_p=weights_truth, weights_q=weights_unfolded)
    return {
        "vlc": vlc_divergence(**shared, n_bins=n_bins, qlims=qlims, bins=bins),
        "chi2": binned_chi2(**shared, n_bins=n_bins, qlims=qlims, bins=bins),
        "wasserstein": wasserstein1(truth_values, unfolded_values,
                                    weights_truth, weights_unfolded),
    }


def aggregate(values: list[float]) -> dict:
    """Mean, sample standard deviation and standard error over repeated runs."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std,
            "stderr": std / np.sqrt(n) if n > 1 else 0.0, "n": n}
