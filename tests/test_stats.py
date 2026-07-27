import numpy as np

from silent_failures.eval.stats import paired_bootstrap_test, holm_bonferroni


def test_paired_bootstrap_detects_real_difference():
    rng = np.random.default_rng(0)
    metric_a = rng.normal(loc=0.85, scale=0.01, size=20)
    metric_b = rng.normal(loc=0.75, scale=0.01, size=20)
    diff, p_value = paired_bootstrap_test(metric_a, metric_b, n_bootstrap=2000, random_state=0)
    assert diff > 0.05
    assert p_value < 0.05


def test_paired_bootstrap_no_difference_case():
    rng = np.random.default_rng(1)
    metric_a = rng.normal(loc=0.80, scale=0.02, size=20)
    metric_b = metric_a + rng.normal(loc=0.0, scale=0.001, size=20)
    diff, p_value = paired_bootstrap_test(metric_a, metric_b, n_bootstrap=2000, random_state=0)
    assert abs(diff) < 0.02


def test_paired_bootstrap_rejects_unpaired_shapes():
    metric_a = np.zeros(10)
    metric_b = np.zeros(11)
    try:
        paired_bootstrap_test(metric_a, metric_b)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_holm_bonferroni_controls_family_wise_error():
    # all null (large p-values) -> nothing should be rejected
    p_values = [0.4, 0.6, 0.9, 0.55]
    reject = holm_bonferroni(p_values, alpha=0.05)
    assert not any(reject)


def test_holm_bonferroni_rejects_clearly_significant_case():
    p_values = [0.0001, 0.6, 0.9, 0.55]
    reject = holm_bonferroni(p_values, alpha=0.05)
    assert reject[0] is True
    assert sum(reject) == 1
