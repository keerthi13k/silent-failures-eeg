"""
Evaluation metrics for cross-institution seizure detection.

Deliberately includes false-alarms-per-hour, the clinical-standard
metric for this task, alongside the usual ML metrics -- AUROC/AUPRC
alone can look strong while remaining clinically unusable.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, cohen_kappa_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) with equal-width probability bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (y_prob > lo) & (y_prob <= hi) if lo > 0 else (y_prob >= lo) & (y_prob <= hi)
        if not np.any(in_bin):
            continue
        bin_conf = y_prob[in_bin].mean()
        bin_acc = y_true[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def false_alarms_per_hour(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window_seconds: float,
) -> float:
    """False alarms per hour -- the domain-standard clinical metric.

    Args:
        y_true: binary ground-truth labels per window (0 = non-seizure).
        y_pred: binary predictions per window.
        window_seconds: duration of each classified window, in seconds
            (e.g. 10.0 for 10-second windows), used to convert a false
            positive count into a per-hour rate.

    Returns:
        False positives per hour of non-seizure recording.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    non_seizure_mask = y_true == 0
    n_non_seizure_windows = non_seizure_mask.sum()
    if n_non_seizure_windows == 0:
        raise ValueError("No non-seizure windows present -- cannot compute FA/hr")
    false_positives = np.sum((y_pred == 1) & non_seizure_mask)
    hours = (n_non_seizure_windows * window_seconds) / 3600.0
    return float(false_positives / hours)


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    window_seconds: float,
    threshold: float = 0.5,
) -> dict:
    """Compute the full metric suite this project reports, in one place,
    so every experiment script calls exactly one function and every
    results table is generated the same way (config-driven, not
    hand-copied numbers).
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "cohens_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "ece": expected_calibration_error(y_true, y_prob),
        "false_alarms_per_hour": false_alarms_per_hour(y_true, y_pred, window_seconds),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    random_state: int | None = 0,
) -> tuple[float, float, float]:
    """Generic bootstrap confidence interval for any (y_true, y_prob) -> float metric.

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    point = metric_fn(y_true, y_prob)
    stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        stats[i] = metric_fn(y_true[idx], y_prob[idx])

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(point), float(lo), float(hi)
