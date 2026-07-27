"""
Maximum Mean Discrepancy (MMD) between two sets of embeddings.

Used to estimate the label-free domain gap between source-domain
(CHB-MIT) and target-domain (Siena) embeddings extracted from a
frozen EEG foundation model encoder. This is H2's core measurement:
does MMD, computed without any target labels, predict how much
performance degrades on the target domain?

Reference: Gretton et al., "A Kernel Two-Sample Test", JMLR 2012.
"""

from __future__ import annotations

import numpy as np


def _pairwise_sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of x and rows of y.

    Args:
        x: (n, d) array.
        y: (m, d) array.

    Returns:
        (n, m) array of squared distances.
    """
    x_sq = np.sum(x ** 2, axis=1, keepdims=True)          # (n, 1)
    y_sq = np.sum(y ** 2, axis=1, keepdims=True).T        # (1, m)
    cross = x @ y.T                                       # (n, m)
    d2 = x_sq + y_sq - 2.0 * cross
    return np.clip(d2, a_min=0.0, a_max=None)


def median_heuristic_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    """Median-heuristic bandwidth (sigma) for the RBF kernel.

    Computed on the pooled sample so the same kernel is used for both
    the K(x,x), K(y,y), and K(x,y) blocks -- required for MMD to be a
    valid metric.
    """
    pooled = np.vstack([x, y])
    d2 = _pairwise_sq_dists(pooled, pooled)
    # exclude the zero diagonal from the median calculation
    n = d2.shape[0]
    off_diag = d2[~np.eye(n, dtype=bool)]
    med = np.median(off_diag)
    if med <= 0:
        med = 1.0
    return float(np.sqrt(med / 2.0))


def rbf_kernel(x: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    """RBF kernel matrix K(x_i, y_j) = exp(-||x_i - y_j||^2 / (2 sigma^2))."""
    d2 = _pairwise_sq_dists(x, y)
    return np.exp(-d2 / (2.0 * sigma ** 2 + 1e-12))


def mmd_squared_unbiased(
    x: np.ndarray,
    y: np.ndarray,
    sigma: float | None = None,
) -> float:
    """Unbiased estimator of MMD^2 between samples x (source) and y (target).

    Args:
        x: (n, d) source-domain embeddings (e.g. CHB-MIT).
        y: (m, d) target-domain embeddings (e.g. Siena).
        sigma: RBF bandwidth. If None, uses the median heuristic on
            the pooled sample (recommended default -- keeps the
            diagnostic label-free and hyperparameter-free).

    Returns:
        Unbiased MMD^2 estimate (can be slightly negative due to the
        unbiased estimator -- this is expected and should NOT be
        clipped to zero, since the raw value is what H2's correlation
        analysis needs).
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2D arrays of shape (n_samples, n_features)")
    if x.shape[1] != y.shape[1]:
        raise ValueError("x and y must have the same embedding dimensionality")

    n, m = x.shape[0], y.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Need at least 2 samples per domain for the unbiased estimator")

    if sigma is None:
        sigma = median_heuristic_bandwidth(x, y)

    kxx = rbf_kernel(x, x, sigma)
    kyy = rbf_kernel(y, y, sigma)
    kxy = rbf_kernel(x, y, sigma)

    # unbiased estimator excludes diagonal terms in the within-domain blocks
    sum_kxx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    sum_kyy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    sum_kxy = kxy.sum() / (n * m)

    return float(sum_kxx + sum_kyy - 2.0 * sum_kxy)


def mmd_with_permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    n_permutations: int = 1000,
    sigma: float | None = None,
    random_state: int | None = 0,
) -> tuple[float, float]:
    """MMD^2 plus a permutation-test p-value for "domains differ".

    Args:
        x, y: source/target embeddings.
        n_permutations: number of label-shuffling permutations.
        sigma: fixed bandwidth to reuse across all permutations
            (computed once on the true split if not given, so the
            permutation null uses a consistent kernel).
        random_state: seed for reproducibility.

    Returns:
        (observed_mmd2, p_value)
    """
    rng = np.random.default_rng(random_state)
    if sigma is None:
        sigma = median_heuristic_bandwidth(x, y)

    observed = mmd_squared_unbiased(x, y, sigma=sigma)

    pooled = np.vstack([x, y])
    n = x.shape[0]
    null_stats = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(pooled.shape[0])
        px, py = pooled[perm[:n]], pooled[perm[n:]]
        null_stats[i] = mmd_squared_unbiased(px, py, sigma=sigma)

    p_value = float(np.mean(null_stats >= observed))
    return observed, p_value
