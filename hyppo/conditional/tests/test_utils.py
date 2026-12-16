from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_raises

from .. import ConditionalDcorr, PartialCorr, PartialDcorr
from .._utils import _CheckInputs


class TestErrorWarn:
    """Tests errors and warnings."""

    def test_error_notndarray(self):
        # raises error if x or y is not a ndarray
        x = np.arange(20)
        y = np.arange(20)
        z = [5] * 20

        for data in permutations((x, y, z)):
            assert_raises(TypeError, _CheckInputs(*data))

    def test_error_shape(self):
        # raises error if number of samples different (n)
        x = np.arange(100).reshape(25, 4)
        y = x.reshape(10, 10)
        z = x.reshape(20, 5)
        assert_raises(ValueError, _CheckInputs(x, y, z))

    def test_error_lowsamples(self):
        # raises error if samples are low (< 3)
        x = np.arange(3)
        y = np.arange(3)
        z = np.arange(3)
        assert_raises(ValueError, _CheckInputs(x, y, z))

    def test_error_nans(self):
        # raises error if inputs contain NaNs
        x = np.arange(20, dtype=float)
        x[0] = np.nan
        assert_raises(ValueError, _CheckInputs(x, x, x))

        y = np.arange(20)
        assert_raises(ValueError, _CheckInputs(x, y, y))

    @pytest.mark.parametrize(
        "reps", [-1, "1"]  # reps is negative  # reps is not integer
    )
    def test_error_reps(self, reps):
        # raises error if reps is negative
        x = np.arange(20)
        assert_raises(ValueError, _CheckInputs(x, x, x, reps=reps))

    def test_max_sims(self):
        # raises error if data contains more dimentions than allowed
        x = np.arange(20).reshape(10, 2)
        y = np.arange(10).reshape(10, 1)
        z = y

        assert_raises(ValueError, _CheckInputs(x, y, z, max_dims=1))

    def test_requires_conditioning_variable(self):
        x = np.arange(20)
        with pytest.raises(TypeError):
            _CheckInputs(x, x)

    @pytest.mark.parametrize("ignore_z_var", [False, True])
    @pytest.mark.parametrize("constant", [0, 1, 2])
    def test_constant_input(self, constant, ignore_z_var):
        inputs = [np.arange(20) for _ in range(3)]
        inputs[constant] = np.ones(20)
        check_input = _CheckInputs(*inputs, ignore_z_var=ignore_z_var)
        check_input()
        assert check_input.is_zero_variance == (constant != 2 or not ignore_z_var)


@pytest.mark.parametrize("test", [ConditionalDcorr, PartialCorr, PartialDcorr])
@pytest.mark.parametrize("constant", [0, 1])
def test_constant_response(test, constant):
    inputs = [np.arange(20) for _ in range(3)]
    inputs[constant] = np.ones(20)
    result = test().test(*inputs)
    assert result == (0.0, 1.0)


@pytest.mark.parametrize("test", [PartialCorr, PartialDcorr])
def test_constant_conditioning_variable(test):
    x = np.arange(20)
    result = test().test(x, x, np.ones_like(x))
    assert result == (0.0, 1.0)
