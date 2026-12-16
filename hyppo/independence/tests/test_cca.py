import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_allclose
from statsmodels.multivariate.cancorr import CanCorr

from hyppo.tools import joint_normal, linear, power
from hyppo.independence import CCA


class TestCCAStat:
    @pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
    def test_univariate_scale(self, scale):
        x = np.arange(1.0, 9.0)
        y = np.array([9, 7, 6, 6, 5, 2, 3, 1])
        expected = abs(np.corrcoef(x, y)[0, 1])
        assert_allclose(CCA().statistic(scale * x, y), expected, rtol=1e-12)
        assert_allclose(CCA().statistic(x, scale * y), expected, rtol=1e-12)

    def test_redundant_columns(self):
        x = np.arange(1.0, 9.0)
        y = x**2
        redundant = np.column_stack((x, 2 * x, np.ones_like(x)))
        expected = abs(np.corrcoef(x, y)[0, 1])
        assert_allclose(CCA().statistic(redundant, y), expected, rtol=1e-12)
        assert CCA().statistic(np.ones_like(x), y) == 0


    @pytest.mark.parametrize("n", [10, 100, 1000])
    @pytest.mark.parametrize("obs_stat", [1.0])
    @pytest.mark.parametrize("obs_pvalue", [1 / 1000])
    def test_linear_oned(self, n, obs_stat, obs_pvalue):
        np.random.seed(123456789)
        x, y = linear(n, 1)
        stat, pvalue = CCA().test(x, y)

        assert_almost_equal(stat, obs_stat, decimal=2)
        assert_almost_equal(pvalue, obs_pvalue, decimal=2)

    @pytest.mark.parametrize("n", [100, 1000, 10000])
    @pytest.mark.parametrize("obs_pvalue", [1 / 1000])
    def test_linear_threed(self, n, obs_pvalue):
        np.random.seed(123456789)
        x, y = joint_normal(n, 3)
        stat, pvalue = CCA().test(x, y)

        assert_allclose(stat, CanCorr(y, x).cancorr[0], rtol=1e-12)
        assert_almost_equal(pvalue, obs_pvalue, decimal=1)

    @pytest.mark.parametrize("n", [1000, 10000])
    def test_rep(self, n):
        x, y = joint_normal(n, 3)
        stat, pvalue = CCA().test(x, y, random_state=2)
        stat2, pvalue2 = CCA().test(x, y, random_state=2)

        assert stat == stat2
        assert pvalue == pvalue2


class TestCCATypeIError:
    def test_oned(self):
        np.random.seed(123456789)
        est_power = power(
            "CCA",
            sim_type="indep",
            sim="multimodal_independence",
            n=1000,
            p=1,
            alpha=0.05,
        )

        assert_almost_equal(est_power, 0.05, decimal=2)
