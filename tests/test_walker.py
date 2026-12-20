"""Tests of the Walker mean stress model (Dowling 2009)."""
import warnings

import numpy as np
import pytest
from scipy import stats

import fatpack
import fatfit

TRUE = dict(logC=17.5, m=5.0, gamma=0.6, s=0.12)


def simulate(R_levels=(-1., 0.1, 0.5), S_levels=(400., 300., 220., 160.),
             reps=6, cap=None, seed=1, **true):
    """Walker test data with stress ranges S at stress ratios R."""
    t = dict(TRUE, **true)
    rng = np.random.default_rng(seed)
    S, R = np.meshgrid(S_levels, R_levels)
    S = np.repeat(S.ravel(), reps)
    R = np.repeat(R.ravel(), reps)
    u = np.log10(2. / (1. - R))
    logN = (t["logC"] - t["m"] * np.log10(S) - t["m"] * (1 - t["gamma"]) * u
            + t["s"] * rng.standard_normal(S.size))
    runout = np.zeros(S.size, bool)
    if cap is not None:
        runout = logN >= np.log10(cap)
        logN = np.minimum(logN, np.log10(cap))
    return S, 10 ** logN, runout, R


def mean_stress(S, R):
    """Mean stress for stress range S at stress ratio R."""
    Smax = S / (1. - R)
    return Smax - S / 2.


@pytest.fixture(scope="module")
def data():
    return fatfit.FatigueTestData(*simulate()[:3], R=simulate()[3])


@pytest.fixture(scope="module")
def fit(data):
    return fatfit.fit_endurance_curve(data, fatfit.WalkerModel())


def test_recovers_parameters():
    S, N, runout, R = simulate(reps=20, seed=3)
    f = fatfit.fit_endurance_curve(fatfit.FatigueTestData(S, N, runout, R=R),
                                   fatfit.WalkerModel())
    assert f.params["m"] == pytest.approx(TRUE["m"], rel=0.05)
    assert f.params["gamma"] == pytest.approx(TRUE["gamma"], abs=0.05)
    # log C is at log S = 0, far outside the data: check life at S = 250
    true_logN = TRUE["logC"] - TRUE["m"] * np.log10(250.)
    assert f.get_quantile_log_endurance(250.) == pytest.approx(true_logN,
                                                              abs=0.03)
    assert f.std == pytest.approx(TRUE["s"], rel=0.15)


def test_equals_dowling_multiple_regression(data, fit):
    """Dowling (2009) Eqs 15-18: regress log(2N) on log(Smax) and
    log((1 - R)/2) with stress amplitudes, b = 1/m1, gamma = m2/m1."""
    Sa = data.S / 2.
    Smax = Sa * 2. / (1. - data.R)
    X = np.column_stack([np.log10(Smax), np.log10((1. - data.R) / 2.),
                         np.ones(len(data))])
    m1, m2, d = np.linalg.lstsq(X, np.log10(2. * data.N), rcond=None)[0]
    b, gamma = 1. / m1, m2 / m1
    assert fit.params["m"] == pytest.approx(-1. / b, rel=1e-5)
    assert fit.params["gamma"] == pytest.approx(gamma, rel=1e-5)


def test_fixed_gamma_equals_fatpack_transformation(data):
    """WalkerModel(gamma=g) is LinearModel on fatpack's equivalent range."""
    g = 0.55
    fw = fatfit.fit_endurance_curve(data, fatfit.WalkerModel(gamma=g))
    Seq = fatpack.find_walker_equivalent_stress(
        data.S, mean_stress(data.S, data.R), g)
    fl = fatfit.fit_endurance_curve(fatfit.FatigueTestData(Seq, data.N))
    assert fw.params["m"] == pytest.approx(fl.params["m"], rel=1e-5)
    assert fw.loc == pytest.approx(fl.loc, rel=1e-6)
    assert fw.std == pytest.approx(fl.std, rel=1e-5)
    assert fw.dof == fl.dof
    # Exact design limits agree too: same design, same tolerance factor
    S, R = np.array([300.]), np.array([0.1])
    Seq0 = fatpack.find_walker_equivalent_stress(S, mean_stress(S, R), g)
    assert fw.get_design_log_endurance(S, R=R) == pytest.approx(
        fl.get_design_log_endurance(Seq0), rel=1e-6)


def test_gamma_one_is_linear_model():
    S, N, runout, _ = simulate(gamma=1.)
    R = simulate(gamma=1.)[3]
    d = fatfit.FatigueTestData(S, N, runout, R=R)
    fw = fatfit.fit_endurance_curve(d, fatfit.WalkerModel(gamma=1.))
    fl = fatfit.fit_endurance_curve(d, check_mean_stress=False)
    assert fw.params["m"] == pytest.approx(fl.params["m"], rel=1e-6)
    assert fw.loc == pytest.approx(fl.loc, rel=1e-6)


def test_mean_stress_input_equals_stress_ratio(data, fit):
    d_sm = fatfit.FatigueTestData(data.S, data.N, data.runout,
                                  Sm=mean_stress(data.S, data.R))
    f = fatfit.fit_endurance_curve(d_sm, fatfit.WalkerModel())
    assert f.params["gamma"] == pytest.approx(fit.params["gamma"], rel=1e-6)
    assert f.loc == pytest.approx(fit.loc, rel=1e-6)


def test_quantile_matches_equivalent_stress(fit):
    """log N at (S, R) equals log N at S_eq on the R = -1 curve."""
    S, R = np.array([250., 180.]), np.array([0.1, 0.5])
    Seq = fatpack.find_walker_equivalent_stress(
        S, mean_stress(S, R), fit.params["gamma"])
    assert fit.get_quantile_log_endurance(S, R=R) == pytest.approx(
        fit.get_quantile_log_endurance(Seq))
    # and the R = -1 mean curve gives the same
    curve = fit.get_mean_curve()
    assert np.log10(curve.get_endurance(Seq)) == pytest.approx(
        fit.get_quantile_log_endurance(S, R=R))


def test_runouts_censored():
    S, N, runout, R = simulate(reps=8, cap=2e6, seed=5)
    assert runout.sum() > 5
    d = fatfit.FatigueTestData(S, N, runout, R=R)
    f = fatfit.fit_endurance_curve(d, fatfit.WalkerModel())
    assert f.params["gamma"] == pytest.approx(TRUE["gamma"], abs=0.1)
    assert f.params["m"] == pytest.approx(TRUE["m"], rel=0.1)
    # Wald and bootstrap design limits with censoring
    wald = f.get_design_log_endurance(250., R=0.1, method="wald")
    boot = f.get_design_log_endurance(250., R=0.1, method="bootstrap",
                                      n_boot=40, seed=0)
    q95 = f.get_quantile_log_endurance(250., 0.95, R=0.1)
    assert wald[0] < q95 and boot[0] < q95
    assert wald[0] == pytest.approx(boot[0], abs=0.1)


def test_no_mixed_mean_stress_warning(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", fatfit.MixedMeanStressWarning)
        fatfit.fit_endurance_curve(data, fatfit.WalkerModel())


def test_design_curve(fit):
    curve = fit.get_design_curve()
    assert isinstance(curve, fatpack.LinearEnduranceCurve)
    assert curve.m == pytest.approx(fit.params["m"])
    assert curve.Sc < fit.get_mean_curve().Sc


def test_covariance_names(fit):
    cov, names = fit.get_covariance()
    assert names == ["m", "gamma", "loc", "logscale"]
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_dof(fit, data):
    assert fit.dof == len(data) - 3
    f = fatfit.fit_endurance_curve(data, fatfit.WalkerModel(m=5.))
    assert f.dof == len(data) - 2


def test_requires_several_stress_ratios():
    S, N, runout, _ = simulate(R_levels=(0.1,))
    d = fatfit.FatigueTestData(S, N, runout, R=0.1)
    with pytest.raises(ValueError, match="two or more stress ratios"):
        fatfit.fit_endurance_curve(d, fatfit.WalkerModel())
    # With gamma fixed a single stress ratio is fine
    fatfit.fit_endurance_curve(d, fatfit.WalkerModel(gamma=0.6))


def test_requires_stress_ratio_or_mean_stress():
    S, N, runout, _ = simulate()
    with pytest.raises(ValueError, match="stress ratio R or mean stress"):
        fatfit.fit_endurance_curve(fatfit.FatigueTestData(S, N, runout),
                                   fatfit.WalkerModel())


def test_invalid_stress_ratio():
    S, N, runout, R = simulate()
    R = R.copy()
    R[0] = 1.5
    with pytest.raises(ValueError, match="S_max > 0"):
        fatfit.fit_endurance_curve(fatfit.FatigueTestData(S, N, runout, R=R),
                                   fatfit.WalkerModel())


def test_warns_on_unusual_gamma():
    S, N, runout, R = simulate(gamma=1.4, reps=10)
    with pytest.warns(UserWarning, match="gamma"):
        fatfit.fit_endurance_curve(fatfit.FatigueTestData(S, N, runout, R=R),
                                   fatfit.WalkerModel())


def test_weibull_life(data):
    f = fatfit.fit_endurance_curve(data, fatfit.WalkerModel(),
                                   dist=stats.gumbel_l)
    assert f.params["gamma"] == pytest.approx(TRUE["gamma"], abs=0.1)


def test_estimate_gamma_steel():
    """Dowling et al. (2009) Eq 20."""
    assert fatfit.WalkerModel.estimate_gamma_steel(1111.) == pytest.approx(
        -0.0002 * 1111. + 0.8818)
    with pytest.warns(UserWarning, match="400-2300"):
        fatfit.WalkerModel.estimate_gamma_steel(3000.)


def test_equals_dowling_stress_life_regression(data, fit):
    """Dowling et al. (2009) Eqs 10-13: log Nf on log(Smax) and
    log((1 - R)/2), with m1 = 1/b and m2 = gamma/b."""
    Smax = data.S / 2. * 2. / (1. - data.R)
    X = np.column_stack([np.log10(Smax), np.log10((1. - data.R) / 2.),
                         np.ones(len(data))])
    m1, m2, d = np.linalg.lstsq(X, np.log10(data.N), rcond=None)[0]
    assert fit.params["m"] == pytest.approx(-m1, rel=1e-5)
    assert fit.params["gamma"] == pytest.approx(m2 / m1, rel=1e-5)


def test_dowling_example_10_4():
    """Dowling (2013) Example 10.4, 2024-T3 Al notched plates: B = -0.2175,
    gamma = 0.7326, A = 1531 MPa (m1 = -4.598, m2 = -3.369, c = 14.644)."""
    data = fatfit.datasets.load_dowling_example_10_4()
    assert len(data) == 28
    assert np.round(data.R[[0, 6, 7]], 3) == pytest.approx(
        [-1., -0.545, -0.5])          # Table E10.4(b)
    assert data.Sm[6] == 69. and data.Sa[6] == 303. - 69.
    f = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
    m, gamma = f.params["m"], f.params["gamma"]
    assert -1. / m == pytest.approx(-0.2175, abs=5e-5)
    assert gamma == pytest.approx(0.7326, abs=5e-5)
    # Dowling uses the amplitude: c = log C - m log 2, A = C**(1/m) / 2
    assert f.loc - m * np.log10(2.) == pytest.approx(14.644, abs=5e-4)
    assert 10 ** (f.loc / m) / 2. == pytest.approx(1531., abs=0.5)
    # Walker equivalent amplitude of the test at Smax = 303, Sm = 69 MPa
    # is Sar = 250.7 MPa, Table E10.4(b)
    Sar = data.Sa[6] * (2. / (1. - data.R[6])) ** (1. - gamma)
    assert Sar == pytest.approx(250.7, abs=0.05)



def test_evaluate_with_mean_stress(fit):
    """Evaluating at a mean stress equals evaluating at the stress ratio."""
    S, R = 150., 0.1
    Sm = mean_stress(np.array(S), R)
    assert fit.get_quantile_log_endurance(S, Sm=Sm) == pytest.approx(
        fit.get_quantile_log_endurance(S, R=R))


def test_dowling_example_10_4_with_fatpack():
    """Fitting fatpack's Walker equivalent ranges with gamma from the
    WalkerModel fit gives the same curve, since S is the range in both."""
    data = fatfit.datasets.load_dowling_example_10_4()
    fw = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
    Seq = fatpack.find_walker_equivalent_stress(data.S, data.Sm,
                                                fw.params["gamma"])
    fl = fatfit.fit_endurance_curve(fatfit.FatigueTestData(Seq, data.N))
    assert fl.params["m"] == pytest.approx(fw.params["m"], rel=1e-5)
    assert fl.loc == pytest.approx(fw.loc, rel=1e-6)
    assert fl.get_mean_curve().Sc == pytest.approx(
        fw.get_mean_curve().Sc, rel=1e-6)
    # Equivalent range of the test at Smax = 303, Sm = 69 MPa: 2 x 250.7
    assert Seq[6] == pytest.approx(2. * 250.7, abs=0.1)
