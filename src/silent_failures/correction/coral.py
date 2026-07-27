"""
CORAL (CORrelation ALignment) feature alignment.

A closed-form, unlabeled-target-only correction: re-color the source
embeddings' second-order statistics (covariance) to match the target
domain's statistics, then classify with a head trained on the
recolored source embeddings. Deliberately NOT a learned/deep
adaptation network -- see the design log for why (isolates the
domain-gap correction as a single, auditable, near-zero-training-cost
step rather than a second research project).

Reference: Sun & Saenko, "Deep CORAL: Correlation Alignment for Deep
Domain Adaptation", ECCV Workshops 2016 (building on the original
CORAL, Sun, Feindt & Saenko, 2016).
"""

from __future__ import annotations

import numpy as np


def _regularized_covariance(x: np.ndarray, eps: float) -> np.ndarray:
    """Feature covariance with a small ridge for numerical stability."""
    x_centered = x - x.mean(axis=0, keepdims=True)
    d = x.shape[1]
    cov = (x_centered.T @ x_centered) / (x.shape[0] - 1)
    return cov + eps * np.eye(d)


def _matrix_sqrt_inv_sqrt(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (cov^{1/2}, cov^{-1/2}) via eigendecomposition.

    cov is symmetric positive-definite (after ridge regularization),
    so eigh is both correct and numerically stable here.
    """
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, a_min=1e-12, a_max=None)
    sqrt_vals = np.sqrt(eigvals)
    cov_sqrt = (eigvecs * sqrt_vals) @ eigvecs.T
    cov_inv_sqrt = (eigvecs * (1.0 / sqrt_vals)) @ eigvecs.T
    return cov_sqrt, cov_inv_sqrt


def fit_coral(source: np.ndarray, target: np.ndarray, eps: float = 1e-3) -> dict:
    """Fit a CORAL whitening/recoloring transform: source -> target statistics.

    Uses ONLY unlabeled target embeddings -- no target labels are
    required or used anywhere in this function. This is what makes
    the correction deployable at a genuinely new institution before
    any local labels exist there.

    Args:
        source: (n_s, d) source-domain (CHB-MIT) embeddings.
        target: (n_t, d) target-domain (Siena) embeddings, unlabeled.
        eps: ridge term added to both covariances for invertibility.

    Returns:
        A dict with the fitted transform components and the means,
        sufficient to call `apply_coral` on new source-domain points.
    """
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target must share embedding dimensionality")

    source_mean = source.mean(axis=0, keepdims=True)
    cov_s = _regularized_covariance(source, eps)
    cov_t = _regularized_covariance(target, eps)

    _, cov_s_inv_sqrt = _matrix_sqrt_inv_sqrt(cov_s)
    cov_t_sqrt, _ = _matrix_sqrt_inv_sqrt(cov_t)

    # whitening (remove source covariance structure) then re-coloring
    # (impose target covariance structure), centered on the source mean
    transform = cov_s_inv_sqrt @ cov_t_sqrt

    return {
        "transform": transform,
        "source_mean": source_mean,
        "target_mean": target.mean(axis=0, keepdims=True),
    }


def apply_coral(embeddings: np.ndarray, coral_fit: dict) -> np.ndarray:
    """Apply a fitted CORAL transform to (typically source-domain, e.g.
    CHB-MIT training) embeddings so a classifier trained on the
    transformed embeddings implicitly matches target-domain statistics.

    Args:
        embeddings: (n, d) embeddings to transform.
        coral_fit: output of `fit_coral`.

    Returns:
        (n, d) transformed embeddings.
    """
    centered = embeddings - coral_fit["source_mean"]
    transformed = centered @ coral_fit["transform"]
    return transformed + coral_fit["target_mean"]
