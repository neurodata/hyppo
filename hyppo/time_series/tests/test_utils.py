import numpy as np
import pytest
from numpy.testing import assert_raises

from ...independence import Dcorr, MGC
from ...tools import compute_dist
from .._utils import _CheckInputs, compute_scale_at_lag, compute_stat


class TestErrorWarn:
    """Tests errors and warnings."""

    def test_error_notndarray(self):
        # raises error if x or y is not a ndarray
        x = np.arange(20)
        y = [5] * 20
        assert_raises(TypeError, _CheckInputs(x, y, max_lag=1))
        assert_raises(TypeError, _CheckInputs(y, x, max_lag=1))

    def test_error_shape(self):
        # raises error if number of samples different (n)
        x = np.arange(100).reshape(25, 4)
        y = x.reshape(10, 10)
        assert_raises(ValueError, _CheckInputs(x, y, max_lag=1))

    def test_error_lowsamples(self):
        # raises error if samples are low (< 3)
        x = np.arange(3)
        y = np.arange(3)
        assert_raises(ValueError, _CheckInputs(x, y, max_lag=1))

    def test_error_nans(self):
        # raises error if inputs contain NaNs
        x = np.arange(20, dtype=float)
        x[0] = np.nan
        assert_raises(ValueError, _CheckInputs(x, x, max_lag=1))

        y = np.arange(20)
        assert_raises(ValueError, _CheckInputs(x, y, max_lag=1))

    @pytest.mark.parametrize(
        "reps", [-1, "1"]  # reps is negative  # reps is not integer
    )
    def test_error_reps(self, reps):
        # raises error if reps is negative
        x = np.arange(20)
        assert_raises(ValueError, _CheckInputs(x, x, reps=reps, max_lag=1))

    @pytest.mark.parametrize(
        "max_lag", [-1, "1"]  # max_lag is negative  # max_lag is not integer
    )
    def test_error_max_lag(self, max_lag):
        # raises error if reps is negative
        x = np.arange(20)
        assert_raises(ValueError, _CheckInputs(x, x, reps=1000, max_lag=max_lag))


@pytest.mark.parametrize("test", [Dcorr, MGC])
def test_lagged_distances(test):
    x = np.array([1, 0, 3, 2, 4, 2, 7, 3]).reshape(-1, 1)
    y = np.array([0, 3, 2, 4, 2, 7, 3, 6]).reshape(-1, 1)
    expected = [test().statistic(x, y), 7 / 8 * test().statistic(x[1:], y[:-1])]
    stat, lag = compute_stat(x, y, test, "euclidean", 1)
    assert stat == pytest.approx(sum(expected))
    assert lag == np.argmax(expected)
    dx, dy = compute_dist(x, y)
    assert compute_stat(dx, dy, test, None, 1) == pytest.approx((stat, lag))


@pytest.mark.parametrize("test", [Dcorr, MGC])
@pytest.mark.parametrize("constant_x", [True, False])
def test_zero_variance_lag(test, constant_x):
    x = np.arange(8).reshape(-1, 1)
    y = x.copy()
    if constant_x:
        x[1:] = 0
    else:
        y[:-1] = 0
    stat, lag = compute_stat(x, y, test, "euclidean", 1)
    assert stat == pytest.approx(test().statistic(x, y))
    assert compute_scale_at_lag(x, y, 1, "euclidean") == (7, 7)
