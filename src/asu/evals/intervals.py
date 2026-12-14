"""Uncertainty of a measured number, by resampling buildings.

Photos of one building are not independent: a model that knows the building gets all of them
right. So the bootstrap draws whole buildings (the manifest's scene groups) with replacement, not
single images. Every function returns a 95% percentile interval unless told otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DRAWS = 2000
SEED = 13


def _draw_counts(n_groups: int, draws: int, seed: int) -> np.ndarray:
    """How often each group appears in each resample: an array of shape (draws, n_groups)."""
    return (
        np.random.default_rng(seed)
        .multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=draws)
        .astype(np.float64)
    )


def _group_sums(values: np.ndarray, groups) -> np.ndarray:
    """Per-group sums of the rows of values, one row per group. Accepts a vector or a matrix."""
    codes, _ = pd.factorize(np.asarray(groups))
    sums = np.zeros((codes.max() + 1,) + values.shape[1:], dtype=np.float64)
    np.add.at(sums, codes, values)
    return sums


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def mean_interval(values, groups, draws: int = DRAWS, seed: int = SEED) -> tuple[float, float]:
    """Interval of the mean of `values` (for example 1 where a prediction is right, 0 where it is wrong)."""
    values = np.asarray(values, dtype=np.float64)
    sums, sizes = _group_sums(values, groups), _group_sums(np.ones_like(values), groups)
    counts = _draw_counts(len(sums), draws, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        return percentile_interval((counts @ sums) / (counts @ sizes))


def macro_interval(values, classes, groups, draws: int = DRAWS, seed: int = SEED) -> tuple[float, float]:
    """Interval of the mean over classes of the per-class mean of `values` (recall averaged over styles).

    The classes are fixed, so every one is in every resample: buildings are drawn within each class.
    """
    frame = pd.DataFrame(
        {
            "value": np.asarray(values, dtype=np.float64),
            "class": np.asarray(classes),
            "group": np.asarray(groups),
        }
    )
    rng = np.random.default_rng(seed)
    per_class = []
    for _, part in frame.groupby("class", sort=True):
        sums, sizes = (
            _group_sums(part["value"].to_numpy(), part["group"]),
            _group_sums(np.ones(len(part)), part["group"]),
        )
        counts = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=draws).astype(np.float64)
        per_class.append((counts @ sums) / (counts @ sizes))
    return percentile_interval(np.mean(per_class, axis=0))


def difference_interval(
    values, is_first, groups, draws: int = DRAWS, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean of `values` where is_first minus the mean where not, with its interval: (difference, low, high).

    For two slices of one evaluation, such as the added styles against the canon styles.
    """
    values, is_first = np.asarray(values, dtype=np.float64), np.asarray(is_first, dtype=bool)
    parts = np.stack([values * is_first, is_first, values * ~is_first, ~is_first], axis=1).astype(np.float64)
    sums = _group_sums(parts, groups)
    counts = _draw_counts(len(sums), draws, seed) @ sums
    with np.errstate(invalid="ignore", divide="ignore"):
        samples = counts[:, 0] / counts[:, 1] - counts[:, 2] / counts[:, 3]
    return float(values[is_first].mean() - values[~is_first].mean()), *percentile_interval(samples)


def paired_interval(
    values_a, values_b, groups, draws: int = DRAWS, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean of values_a minus mean of values_b on the same images: (difference, low, high).

    For two models on the same images. Pairing removes the variation
    between images, so small differences can be told from none.
    """
    gap = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    return float(gap.mean()), *mean_interval(gap, groups, draws, seed)


def sign_test(values_a, values_b, groups) -> tuple[int, int, float]:
    """(buildings on which A is right more often, buildings on which B is, exact two-sided p-value that both are equally likely).

    One sign per building and not per photo: photos of one building are mostly won or lost
    together, and counted one by one they make a difference look surer than it is. A building on
    which the two are right equally often says nothing and is left out (McNemar's test over buildings).
    """
    from scipy.stats import binomtest

    gap = _group_sums(np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64), groups)
    a_better, b_better = int((gap > 0).sum()), int((gap < 0).sum())
    return (
        a_better,
        b_better,
        1.0 if a_better + b_better == 0 else float(binomtest(a_better, a_better + b_better, 0.5).pvalue),
    )
