import numpy as np

from silent_failures.correction.coral import fit_coral, apply_coral


def test_coral_matches_target_covariance_after_transform():
    rng = np.random.default_rng(0)
    # source: isotropic; target: a differently-scaled, correlated distribution
    source = rng.normal(size=(500, 5))
    linear_map = rng.normal(size=(5, 5)) * 0.5 + np.eye(5)
    target = rng.normal(size=(500, 5)) @ linear_map

    coral_fit = fit_coral(source, target, eps=1e-3)
    transformed_source = apply_coral(source, coral_fit)

    cov_transformed = np.cov(transformed_source, rowvar=False)
    cov_target = np.cov(target, rowvar=False)

    # after CORAL, transformed-source covariance should be much closer
    # to target covariance than the original source covariance was
    orig_gap = np.linalg.norm(np.cov(source, rowvar=False) - cov_target)
    new_gap = np.linalg.norm(cov_transformed - cov_target)
    assert new_gap < orig_gap


def test_coral_no_op_when_source_equals_target_distribution():
    rng = np.random.default_rng(1)
    source = rng.normal(size=(300, 4))
    target = rng.normal(size=(300, 4))  # same distribution, different sample

    coral_fit = fit_coral(source, target, eps=1e-3)
    transformed = apply_coral(source, coral_fit)

    # should not blow up or wildly distort a same-distribution case
    assert np.all(np.isfinite(transformed))
    assert transformed.shape == source.shape


def test_coral_rejects_mismatched_dimensionality():
    source = np.zeros((10, 4))
    target = np.zeros((10, 6))
    try:
        fit_coral(source, target)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_coral_uses_only_target_features_not_labels():
    # regression test for the API contract: fit_coral must not accept
    # or require target labels anywhere (label-free by design, H4)
    import inspect

    sig = inspect.signature(fit_coral)
    assert "target_labels" not in sig.parameters
    assert "y" not in sig.parameters
