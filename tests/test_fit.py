"""Verification of fatfit against ASTM E739, ISO 12107 and ASTM E3498."""
import numpy as np
import pytest
from scipy import stats

import fatpack
import fatfit
from fatfit import datasets


@pytest.fixture(scope="module")
def e739_fit():
    return fatfit.fit_endurance_curve(datasets.load_astm_e739_example1())


@pytest.fixture(scope="module")
def stainless():
    return datasets.load_astm_e3498_stainless_steel()


def aic_cycles(fit):
    """AIC with the likelihood in terms of the density of N (as E3498)."""
    d = fit.data
    llN = fit.loglik - np.sum(np.log(d.N[~d.runout] * np.log(10.)))
    return 2 * fit.n_free - 2 * llN


# -- Data -------------------------------------------------------------------
def test_data_is_censored_data():
    d = datasets.load_astm_e3498_stainless_steel()
    assert isinstance(d, stats.CensoredData)
    assert len(d) == 30 and d.num_censored() == 6
    assert np.all(d.runout[-6:]) and not np.any(d.runout[:-6])


@pytest.mark.parametrize("how, n, n_runout", [
    ("censored", 30, 6), ("ignore", 24, 0), ("failure", 30, 0)])
def test_treat_runouts(stainless, how, n, n_runout):
    d = stainless.treat_runouts(how)
    assert len(d) == n and d.num_censored() == n_runout


def test_invalid_input():
    with pytest.raises(ValueError):
        fatfit.FatigueTestData([1., 2.], [10.])
    with pytest.raises(ValueError):
        fatfit.FatigueTestData([1., -2.], [10., 20.])
    with pytest.raises(TypeError):
        fatfit.fit_endurance_curve(stats.CensoredData([1., 2., 3.]))


# -- ASTM E739 ----------------------------------------------------------------
def test_e739_estimates(e739_fit):
    """E739 8.3.1.3: A = -0.24474, B = -1.45144, s = 0.1058, with
    log N = A + B log(Sa). fatfit uses the range S = 2 Sa."""
    A = e739_fit.loc - e739_fit.params["m"] * np.log10(2.)
    assert A == pytest.approx(-0.24474, abs=5e-6)
    assert e739_fit.loc == pytest.approx(0.19219, abs=5e-5)
    assert -e739_fit.params["m"] == pytest.approx(-1.45144, abs=5e-6)
    assert e739_fit.std == pytest.approx(0.1058, abs=5e-5)
    assert e739_fit.dof == 7


def test_ml_equals_least_squares(stainless):
    """Without run-outs, normal ML gives the least squares line."""
    d = stainless.treat_runouts("ignore")
    fit = fatfit.fit_endurance_curve(d)
    B, A = np.polyfit(np.log10(d.S), np.log10(d.N), 1)
    assert fit.params["m"] == pytest.approx(-B, rel=1e-6)
    assert fit.loc == pytest.approx(A, rel=1e-6)


def test_fixed_slope_intercept():
    """Fixed slope: log C = mean(log N + m log S), dof = n - 1."""
    d = datasets.load_astm_e739_example1()
    fit = fatfit.fit_endurance_curve(d, fatfit.LinearModel(m=1.5))
    assert fit.loc == pytest.approx(np.mean(np.log10(d.N)
                                            + 1.5 * np.log10(d.S)))
    assert fit.dof == 8


def test_std_confidence_interval_exact(e739_fit):
    s, dof = e739_fit.std, e739_fit.dof
    lo = s * np.sqrt(dof / stats.chi2.ppf(0.975, dof))
    hi = s * np.sqrt(dof / stats.chi2.ppf(0.025, dof))
    assert e739_fit.get_std_confidence_interval(0.95) == pytest.approx(
        (lo, hi))


def test_covariance_matches_closed_form(e739_fit):
    d = e739_fit.data
    x = np.log10(d.S)
    n, Sxx, s = x.size, np.sum((x - x.mean()) ** 2), e739_fit.scale
    cov, names = e739_fit.get_covariance()
    se = dict(zip(names, np.sqrt(np.diag(cov))))
    assert names == ["m", "loc", "logscale"]
    assert se["m"] == pytest.approx(s / np.sqrt(Sxx), rel=1e-5)
    assert se["loc"] == pytest.approx(
        s * np.sqrt(1. / n + x.mean() ** 2 / Sxx), rel=1e-5)
    assert se["logscale"] == pytest.approx(1. / np.sqrt(2 * n), rel=1e-5)


# -- ISO 12107 ----------------------------------------------------------------
@pytest.mark.parametrize("dof, p, conf, k", [
    (6, 0.90, 0.95, 2.755),    # ISO 12107 Table B.1 and Annex A.1
    (10, 0.95, 0.90, 2.503),
    (20, 0.99, 0.95, 3.262),
    (2, 0.999, 0.95, 13.86),
])
def test_tolerance_factor_iso12107_table_b1(dof, p, conf, k):
    assert fatfit.tolerance_factor(dof + 1, dof, p, conf) == pytest.approx(
        k, abs=0.006)


# -- ASTM E3498 ---------------------------------------------------------------
@pytest.mark.parametrize("dist, aic", [(stats.norm, 519.06),
                                       (stats.gumbel_l, 521.82)])
def test_e3498_table4_aic(stainless, dist, aic):
    """E3498 Table 4: Basquin fatigue-life models, censored run-outs."""
    fit = fatfit.fit_endurance_curve(stainless, dist=dist)
    assert aic_cycles(fit) == pytest.approx(aic, abs=0.01)


def test_runout_treatment_matters(stainless):
    """Ignoring run-outs puts the median below the run-out life."""
    S = 0.60    # strain range, run-outs at amplitude 0.30 %
    fits = {how: fatfit.fit_endurance_curve(stainless.treat_runouts(how))
            for how in ("censored", "ignore", "failure")}
    N50 = {k: 10 ** f.get_quantile_log_endurance(S) for k, f in fits.items()}
    assert N50["ignore"] < 1e6
    assert N50["ignore"] < N50["failure"] < N50["censored"]


def test_lr_std_interval_contains_estimate(stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    lo, hi = fit.get_std_confidence_interval(0.95)
    assert lo < fit.std < hi


def test_weibull_std():
    fit = fatfit.fit_endurance_curve(
        datasets.load_astm_e3498_stainless_steel(), dist=stats.gumbel_l)
    assert fit.std == pytest.approx(fit.scale * np.pi / np.sqrt(6))


# -- Design curves ------------------------------------------------------------
def test_design_bounds_agree(stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    wald = fit.get_design_log_endurance([0.8], method="wald")
    boot = fit.get_design_log_endurance([0.8], method="bootstrap",
                                        n_boot=100, seed=0)
    q95 = fit.get_quantile_log_endurance([0.8], 0.95)
    assert wald[0] < q95[0] and boot[0] < q95[0]
    assert wald[0] == pytest.approx(boot[0], abs=0.05)


def test_exact_design_limit_fixed_slope():
    """Fixed slope: mean - k s with Owen's k for n_eff = n, dof = n - 1."""
    d = datasets.load_astm_e739_example1()
    fit = fatfit.fit_endurance_curve(d, fatfit.LinearModel(m=1.5))
    k = fatfit.tolerance_factor(9, 8, 0.95, 0.75)
    expected = fit.get_quantile_log_endurance(0.01) - k * fit.std
    assert fit.get_design_log_endurance(0.01)[0] == pytest.approx(expected)


def test_exact_requires_complete_normal(stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    with pytest.raises(ValueError):
        fit.get_design_log_endurance(0.4, method="exact")


def test_curves_are_fatpack_curves(e739_fit):
    mean = e739_fit.get_mean_curve()
    design = e739_fit.get_design_curve()
    assert isinstance(mean, fatpack.LinearEnduranceCurve)
    assert isinstance(design, fatpack.LinearEnduranceCurve)
    assert design.Sc < mean.Sc
    # The mean curve reproduces the fitted log-life
    S = 0.005
    assert np.log10(mean.get_endurance(S)) == pytest.approx(
        e739_fit.get_quantile_log_endurance(S))


def test_life_distribution_is_lognormal(e739_fit):
    S = 0.005
    life = e739_fit.get_life_distribution(S)
    assert np.log10(life.median()) == pytest.approx(
        e739_fit.get_quantile_log_endurance(S))


def test_known_std():
    d = datasets.load_astm_e3498_stainless_steel()
    fit = fatfit.fit_endurance_curve(d, fscale=0.2)
    assert fit.std == 0.2
    assert fit.get_std_confidence_interval() == (0.2, 0.2)
    _, names = fit.get_covariance()
    assert names == ["m", "loc"]


# -- R squared ----------------------------------------------------------------
def test_rsquared_e739_equals_correlation():
    fit = fatfit.fit_endurance_curve(fatfit.datasets.load_astm_e739_example1())
    d = fit.data
    r = np.corrcoef(np.log10(d.S), np.log10(d.N))[0, 1]
    assert fit.rsquared == pytest.approx(r**2, rel=1e-6)
    assert fit.rsquared == pytest.approx(0.9861, abs=1e-4)


def test_rsquared_cox_snell_equals_ols_without_runouts():
    fit = fatfit.fit_endurance_curve(fatfit.datasets.load_astm_e739_example2())
    null = fit._null_fit()
    r2_cs = 1 - np.exp(-2 * (fit.loglik - null.loglik) / len(fit.data))
    assert fit.rsquared == pytest.approx(r2_cs, rel=1e-5)


def test_rsquared_walker_equals_multiple_regression():
    data = fatfit.datasets.load_dowling_example_10_4()
    fit = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
    X = np.column_stack([np.ones(len(data)), np.log10(data.S),
                         np.log10(2. / (1. - data.R))])
    y = np.log10(data.N)
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    assert fit.rsquared == pytest.approx(
        1 - res @ res / np.sum((y - y.mean())**2), rel=1e-6)


def test_rsquared_with_runouts(stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    assert 0. < fit.rsquared < 1.
    assert fit.rsquared == pytest.approx(0.9418, abs=1e-4)
    weibull = fatfit.fit_endurance_curve(stainless, dist=stats.gumbel_l)
    assert 0. < weibull.rsquared < 1.


def test_rsquared_fixed_slope():
    fit = fatfit.fit_endurance_curve(
        fatfit.datasets.load_astm_e739_example1(), fatfit.LinearModel(m=3.))
    assert fit.rsquared < fatfit.fit_endurance_curve(
        fatfit.datasets.load_astm_e739_example1()).rsquared
