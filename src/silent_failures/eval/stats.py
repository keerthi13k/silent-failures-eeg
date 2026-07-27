"""
Statistical testing utilities.

Used for every model-vs-model or condition-vs-condition comparison in
this project (e.g. BIOT vs. LaBraM, with vs. without CORAL). Point
estimates alone are not reported anywhere in this project without an
accompanying interval or test -- see design log.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap_test(
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    n_bootstrap: int = 5000,
    random_state: int | None = 0,
) -> tuple[float, float]:
    """Paired bootstrap test for whether metric_a differs from metric_b.

    Args:
        metric_a, metric_b: paired per-seed (or per-fold) metric
            values for condition A and condition B -- e.g. AUROC per
            random seed for "with CORAL" vs. "without CORAL", same
            seeds on both sides.
        n_bootstrap: number of resamples.
        random_state: seed for reproducibility.

    Returns:
        (observed_difference, p_value) where observed_difference =
        mean(metric_a) - mean(metric_b), and p_value is a two-sided
        bootstrap p-value for the null that the true difference is 0.
    """
    metric_a = np.asarray(metric_a)
    metric_b = np.asarray(metric_b)
    if metric_a.shape != metric_b.shape:
        raise ValueError("metric_a and metric_b must be paired (same shape)")

    diffs = metric_a - metric_b
    observed = float(diffs.mean())

    rng = np.random.default_rng(random_state)
    n = len(diffs)
    # center the differences under the null (mean-zero) before resampling
    centered = diffs - observed
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = centered[idx].mean()

    p_value = float(np.mean(np.abs(boot_means) >= np.abs(observed)))
    return observed, p_value


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down correction for multiple comparisons.

    Args:
        p_values: raw p-values, in the order the comparisons were
            defined (order does not need to be sorted by the caller).
        alpha: family-wise error rate to control.

    Returns:
        List of booleans, same order as input, True where the
        hypothesis is rejected (significant) after correction.
    """
    p_values = np.asarray(p_values)
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]

    reject_sorted = np.zeros(m, dtype=bool)
    for i, p in enumerate(sorted_p):
        threshold = alpha / (m - i)
        if p <= threshold:
            reject_sorted[i] = True
        else:
            # Holm-Bonferroni stops rejecting once one test fails
            break

    reject = np.zeros(m, dtype=bool)
    reject[order] = reject_sorted
    return reject.tolist()
