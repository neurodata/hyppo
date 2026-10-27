import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_array_equal, assert_array_less
from sklearn.metrics import pairwise_distances

from ...independence import MGC
from ...tools import nonlinear_process, w_shaped
from .. import MGCX


class TestMGCXStat:
    def test_multiple_lags(self):
        n = 10
        x = np.arange(1, n + 1).reshape(n, 1)
        y = np.arange(1, n + 1).reshape(n, 1)
        pvalue = MGCX(max_lag=3).test(x, y)[1]
        assert_array_less(pvalue, 0.05)

    def test_nonlinear(self):
        np.random.seed(123456789)

        x, y = nonlinear_process(120, lag=1)
        _, pvalue, mgcx_dict = MGCX(max_lag=1).test(x, y)
        opt_lag = mgcx_dict["opt_lag"]

        assert_almost_equal(pvalue, 1 / 1000, decimal=2)
        assert_almost_equal(opt_lag, 1, decimal=0)

    @pytest.mark.parametrize("max_lag", [1, 3])
    def test_lagged_stat(self, max_lag):
        # MGCX sums (n - j) / n * MGC(x[j:n], y[0:(n - j)]) over the lags j
        np.random.seed(123456789)
        x, y = nonlinear_process(100, lag=1)
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)
        n = x.shape[0]

        stat = MGCX(max_lag=max_lag).statistic(x, y)[0]
        obs_stat = np.sum(
            [
                (n - j) / n * MGC().statistic(x[j:n], y[0 : (n - j)])
                for j in range(max_lag + 1)
            ]
        )

        assert_almost_equal(stat, obs_stat)

    def test_distance_input(self):
        # precomputed distance matrices give the same statistic as the data
        np.random.seed(123456789)
        x, y = nonlinear_process(100, lag=1)
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)
        distx = pairwise_distances(x)
        disty = pairwise_distances(y)

        stat = MGCX(max_lag=3).statistic(x, y)[0]
        stat_dist = MGCX(compute_distance=None, max_lag=3).statistic(distx, disty)[0]

        assert_almost_equal(stat, stat_dist)

    def test_opt_scale_at_opt_lag(self):
        # opt_scale is the optimal scale of MGC(x[opt_lag:n], y[0:(n - opt_lag)])
        np.random.seed(123456789)
        x, y = nonlinear_process(100, lag=1)
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)
        n = x.shape[0]

        _, opt_lag, opt_scale = MGCX(max_lag=1).statistic(x, y)
        mgc_dict = MGC().test(x[opt_lag:n], y[0 : (n - opt_lag)], reps=0)[2]

        assert_almost_equal(opt_lag, 1, decimal=0)
        assert_array_equal(opt_scale, mgc_dict["opt_scale"])

    def test_opt_scale_lag0(self):
        np.random.seed(123456789)
        x, y = w_shaped(50, 1)

        mgcx_dict = MGCX(max_lag=0).test(x, y, reps=0)[2]
        mgc_dict = MGC().test(x, y, reps=0)[2]

        assert_array_equal(mgcx_dict["opt_scale"], mgc_dict["opt_scale"])

    # TO DO: Fix when repeated values are fixed in classic MGC.
    # def test_lag0(self):
    #     x, y = cross_corr_ar(20, lag=1, phi=0.9)

    #     stat1 = MGC().test(x, y)[0]
    #     stat2 = MGCX(max_lag=0).test(x, y)[0]

    #     assert_almost_equal(stat1, stat2, decimal=0)

    def test_optimal_scale_linear(self):
        n = 10
        x = np.arange(n)
        y = x
        mgcx_dict = MGCX().test(x, y, reps=100)[2]
        opt_scale = mgcx_dict["opt_scale"]
        assert_almost_equal(opt_scale[0], n, decimal=0)
        assert_almost_equal(opt_scale[1], n, decimal=0)

    def test_optimal_scale_nonlinear(self):
        n = 7
        x = np.arange(n)
        y = x**2
        mgcx_dict = MGCX().test(x, y, reps=100)[2]
        opt_scale = mgcx_dict["opt_scale"]
        assert_array_less(opt_scale[0], n)
        assert_array_less(opt_scale[1], n)

    def test_rep_linear(self):
        n = 10
        x = np.arange(n)
        y = x
        mgcx_dict = MGCX().test(x, y, reps=100, random_state=2)[2]
        opt_scale = mgcx_dict["opt_scale"]
        mgcx_dict2 = MGCX().test(x, y, reps=100, random_state=2)[2]
        opt_scale2 = mgcx_dict2["opt_scale"]

        assert opt_scale == opt_scale2

    def test_rep_nonlinear(self):
        n = 7
        x = np.arange(n)
        y = x**2
        mgcx_dict = MGCX().test(x, y, reps=100, random_state=2)[2]
        opt_scale = mgcx_dict["opt_scale"]
        mgcx_dict2 = MGCX().test(x, y, reps=100, random_state=2)[2]
        opt_scale2 = mgcx_dict2["opt_scale"]

        assert opt_scale == opt_scale2
