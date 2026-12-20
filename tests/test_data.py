"""Tests of FatigueTestData: stress ratio and mean stress metadata."""
import warnings
from importlib.metadata import version

import numpy as np
import pytest

import fatfit
from fatfit import datasets


@pytest.fixture
def mixed():
    """Two stress ratios, with a run-out at each."""
    S = [200., 150., 100., 80., 200., 150., 100., 80.]
    N = [1e5, 3e5, 1.1e6, 1e7, 2e5, 5e5, 2.1e6, 1e7]
    runout = [False, False, False, True] * 2
    R = [0.5] * 4 + [-1.] * 4
    return fatfit.FatigueTestData(S, N, runout, R=R)


def test_scalar_is_broadcast():
    d = fatfit.FatigueTestData([200., 100.], [1e5, 1e6], R=0.1)
    assert np.all(d.R == 0.1)
    d = fatfit.FatigueTestData([200., 100.], [1e5, 1e6], Sm=50.)
    assert np.all(d.Sm == 50.)


def test_amplitude_is_half_range():
    d = fatfit.FatigueTestData([200., 100.], [1e5, 1e6])
    assert np.array_equal(d.Sa, [100., 50.])


def test_mean_stress_from_stress_ratio():
    """Sm = Sa (1 + R) / (1 - R), with Sa = S/2."""
    R = np.array([-1., 0., 0.1, 0.5, -2.])
    d = fatfit.FatigueTestData(np.full(5, 200.), np.full(5, 1e5), R=R)
    Sa = 100.
    assert d.Sm == pytest.approx(Sa * (1. + R) / (1. - R))
    Smax, Smin = d.Sm + Sa, d.Sm - Sa
    assert Smin / Smax == pytest.approx(R)
    assert Smax - Smin == pytest.approx(d.S)


def test_stress_ratio_from_mean_stress():
    Sm = np.array([0., 50., 100., -40.])
    S = np.full(4, 200.)
    d = fatfit.FatigueTestData(S, np.full(4, 1e5), Sm=Sm)
    Sa = S / 2.
    assert d.R == pytest.approx((Sm - Sa) / (Sm + Sa))
    # and back again
    d2 = fatfit.FatigueTestData(S, np.full(4, 1e5), R=d.R)
    assert d2.Sm == pytest.approx(Sm, abs=1e-12)


def test_zero_max_stress():
    """S_max = 0: R = -inf, Sm = -Sa."""
    d = fatfit.FatigueTestData([200.], [1e5], Sm=-100.)
    assert d.R[0] == -np.inf
    d = fatfit.FatigueTestData([200.], [1e5], R=-np.inf)
    assert d.Sm[0] == -100.


def test_consistent_R_and_Sm():
    fatfit.FatigueTestData([200., 100.], [1e5, 1e6], R=0., Sm=[100., 50.])
    with pytest.raises(ValueError, match="inconsistent"):
        fatfit.FatigueTestData([200., 100.], [1e5, 1e6], R=0., Sm=100.)
    with pytest.raises(ValueError):
        fatfit.FatigueTestData([200.], [1e5], R=1.)


def test_not_given_is_none():
    d = datasets.load_astm_e739_example1()
    assert d.R is None and d.Sm is None
    assert d.get_levels("R") is None


def test_wrong_length():
    with pytest.raises(ValueError):
        fatfit.FatigueTestData([200., 100.], [1e5, 1e6], R=[0.1, 0.1, 0.1])


def test_order_follows_failures_then_runouts():
    d = fatfit.FatigueTestData([200., 100., 150.], [1e5, 1e7, 3e5],
                               runout=[False, True, False], R=[.1, .2, .3])
    assert np.array_equal(d.S, [200., 150., 100.])
    assert np.array_equal(d.R, [.1, .3, .2])
    assert np.array_equal(d.runout, [False, False, True])


def test_levels(mixed):
    assert np.array_equal(mixed.get_levels("R"), [-1., 0.5])
    # Sm derived from R = 0.5 for ranges 80-200: Sm = 3 Sa = 1.5 S
    assert np.array_equal(mixed.get_levels("Sm"), [0., 120., 150., 225.,
                                                    300.])
    with pytest.raises(ValueError):
        mixed.get_levels("S")


def test_levels_rounding():
    d = fatfit.FatigueTestData([200., 100.], [1e5, 1e6], R=[0.1, 0.1000001])
    assert d.get_levels("R").size == 1
    assert d.get_levels("R", decimals=9).size == 2


def test_split_by(mixed):
    parts = mixed.split_by("R")
    assert sorted(parts) == [-1., 0.5]
    for R, d in parts.items():
        assert len(d) == 4 and d.num_censored() == 1
        assert np.all(d.R == R)
    assert np.allclose(parts[0.5].Sm, 1.5 * parts[0.5].S)
    # Each part is a single level: no warning when fitting
    with warnings.catch_warnings():
        warnings.simplefilter("error", fatfit.MixedMeanStressWarning)
        fatfit.fit_endurance_curve(parts[-1.], fatfit.LinearModel(m=3))


def test_split_by_missing():
    with pytest.raises(ValueError):
        datasets.load_astm_e739_example1().split_by("R")


@pytest.mark.parametrize("how", ["censored", "ignore", "failure"])
def test_treat_runouts_keeps_metadata(mixed, how):
    d = mixed.treat_runouts(how)
    n = 6 if how == "ignore" else 8
    assert d.R.size == n and d.Sm.size == n
    assert set(d.R) == {0.5, -1.}


def test_ignore_runouts_drops_matching_metadata():
    d = fatfit.FatigueTestData([200., 100., 150.], [1e5, 1e7, 3e5],
                               runout=[False, True, False], R=[.1, .2, .3])
    assert np.array_equal(d.treat_runouts("ignore").R, [.1, .3])


def test_check_mean_stress(mixed):
    single = datasets.load_astm_e3498_stainless_steel()
    assert single.check_mean_stress()
    # Constant R (Sm varies with S) and constant Sm (R varies with S) are
    # both a single level
    S, N = [200., 150., 100.], [1e5, 3e5, 1e6]
    assert fatfit.FatigueTestData(S, N, R=0.1).check_mean_stress()
    assert fatfit.FatigueTestData(S, N, Sm=100.).check_mean_stress()
    assert fatfit.FatigueTestData(S, N).check_mean_stress()
    with pytest.warns(fatfit.MixedMeanStressWarning, match="R"):
        assert not mixed.check_mean_stress()


def test_fit_warns_on_mixed_mean_stress(mixed):
    with pytest.warns(fatfit.MixedMeanStressWarning) as record:
        fatfit.fit_endurance_curve(mixed)
    # The warning points at the caller, not inside fatfit
    assert record[0].filename == __file__


def test_fit_warning_can_be_disabled(mixed):
    with warnings.catch_warnings():
        warnings.simplefilter("error", fatfit.MixedMeanStressWarning)
        fatfit.fit_endurance_curve(mixed, check_mean_stress=False)


def test_e3498_datasets_are_fully_reversed():
    for d in (datasets.load_astm_e3498_stainless_steel(),
              datasets.load_astm_e3498_nitinol()):
        assert np.all(d.R == -1.)


def test_version_matches_metadata():
    # Catches a stale install: the installed metadata must match the
    # imported source
    assert version("fatfit") == fatfit.__version__
