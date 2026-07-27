import numpy as np

from silent_failures.diagnostics.mmd import (
    mmd_squared_unbiased,
    median_heuristic_bandwidth,
    mmd_with_permutation_test,
)


def test_mmd_near_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    y = rng.normal(size=(200, 8))
    mmd2 = mmd_squared_unbiased(x, y)
    # same distribution -> MMD^2 should be small (near zero, can be
    # slightly negative for the unbiased estimator)
    assert abs(mmd2) < 0.05


def test_mmd_large_for_clearly_different_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=0.0, size=(200, 8))
    y = rng.normal(loc=5.0, size=(200, 8))
    mmd2 = mmd_squared_unbiased(x, y)
    assert mmd2 > 0.3


def test_mmd_is_symmetric():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=0.0, size=(120, 4))
    y = rng.normal(loc=1.5, size=(150, 4))
    sigma = median_heuristic_bandwidth(x, y)
    mmd_xy = mmd_squared_unbiased(x, y, sigma=sigma)
    mmd_yx = mmd_squared_unbiased(y, x, sigma=sigma)
    assert abs(mmd_xy - mmd_yx) < 1e-8


def test_mmd_rejects_mismatched_dimensionality():
    x = np.zeros((10, 4))
    y = np.zeros((10, 5))
    try:
        mmd_squared_unbiased(x, y)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_permutation_test_p_value_range():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(60, 3))
    y = rng.normal(loc=3.0, size=(60, 3))
    _, p_value = mmd_with_permutation_test(x, y, n_permutations=200, random_state=0)
    assert 0.0 <= p_value <= 1.0
    # a clear shift should be detected as significant at typical alpha
    assert p_value < 0.05
