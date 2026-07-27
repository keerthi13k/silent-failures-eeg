import numpy as np

from silent_failures.eval.metrics import (
    expected_calibration_error,
    false_alarms_per_hour,
    compute_all_metrics,
    bootstrap_ci,
)


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    rng = np.random.default_rng(0)
    y_prob = rng.uniform(0, 1, size=5000)
    y_true = (rng.uniform(0, 1, size=5000) < y_prob).astype(int)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece < 0.03


def test_ece_is_high_for_badly_calibrated_predictions():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.95, 0.95, 0.95, 0.95, 0.05, 0.05, 0.05, 0.05])  # inverted confidence
    ece = expected_calibration_error(y_true, y_prob, n_bins=2)
    assert ece > 0.5


def test_false_alarms_per_hour_basic_case():
    # 3600 non-seizure windows of 1 second = 1 hour of non-seizure data
    y_true = np.zeros(3600, dtype=int)
    y_pred = np.zeros(3600, dtype=int)
    y_pred[:10] = 1  # 10 false positives in 1 hour
    fa = false_alarms_per_hour(y_true, y_pred, window_seconds=1.0)
    assert abs(fa - 10.0) < 1e-9


def test_false_alarms_per_hour_raises_without_non_seizure_windows():
    y_true = np.ones(10, dtype=int)
    y_pred = np.ones(10, dtype=int)
    try:
        false_alarms_per_hour(y_true, y_pred, window_seconds=10.0)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_compute_all_metrics_returns_expected_keys():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    y_prob = rng.uniform(0, 1, size=500)
    result = compute_all_metrics(y_true, y_prob, window_seconds=10.0)
    expected_keys = {"auroc", "auprc", "cohens_kappa", "ece", "false_alarms_per_hour"}
    assert expected_keys.issubset(result.keys())


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=300)
    y_prob = rng.uniform(0, 1, size=300)

    from sklearn.metrics import roc_auc_score

    point, lo, hi = bootstrap_ci(y_true, y_prob, roc_auc_score, n_bootstrap=200)
    assert lo <= point <= hi
