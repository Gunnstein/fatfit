import numpy as np
import pytest

import fatfit
import fatfit.plotting as fp

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


@pytest.fixture
def stainless():
    return fatfit.datasets.load_astm_e3498_stainless_steel()


def test_plot_data_failures_and_runouts(ax, stainless):
    out = fp.plot_data(stainless, ax=ax, label="steel")
    assert out is ax
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    fail, ro = ax.lines
    assert len(fail.get_xdata()) == (~stainless.runout).sum()
    assert len(ro.get_xdata()) == stainless.runout.sum()
    assert ro.get_markerfacecolor() == "none"
    assert fail.get_color() == ro.get_color()
    assert len(ax.texts) == stainless.runout.sum()      # one arrow each
    assert [h.get_label() for h in ax.get_legend_handles_labels()[0]] \
        == ["steel"]
    # N on the horizontal axis, stress range on the vertical
    np.testing.assert_allclose(sorted(fail.get_ydata()),
                               sorted(stainless.S[~stainless.runout]))


def test_plot_data_by_level(ax):
    data = fatfit.datasets.load_dowling_example_10_4()
    fp.plot_data(data, ax=ax, by="Sm")
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Sm = 0", "Sm = 69", "Sm = 138", "Sm = 207"]
    assert len({line.get_color() for line in ax.lines}) == 4


def test_plot_data_requires_fatigue_test_data(ax):
    with pytest.raises(TypeError):
        fp.plot_data([1, 2], ax=ax)


def test_plot_curve_fatpack_curve(ax, stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    curve = fit.get_mean_curve()
    fp.plot_curve(curve, ax=ax, N_range=(1e3, 1e7), n=9, label="mean")
    line, = ax.lines
    N = line.get_xdata()
    np.testing.assert_allclose(N[[0, -1]], [1e3, 1e7])
    assert len(N) == 9
    np.testing.assert_allclose(
        np.log10(N), fit.get_quantile_log_endurance(line.get_ydata()))


def test_plot_curve_trilinear_cutoff_is_horizontal(ax):
    import fatpack
    curve = fatpack.TriLinearEnduranceCurve(71)
    fp.plot_curve(curve, ax=ax, N_range=(1e4, 1e10))
    N, S = ax.lines[0].get_xdata(), ax.lines[0].get_ydata()
    assert np.all(np.isfinite(S))
    np.testing.assert_allclose(S[N > 2 * curve.Nl], curve.Sl)


def test_plot_curve_default_range_follows_axes(ax, stainless):
    import fatpack
    fp.plot_data(stainless, ax=ax)
    xlim = ax.get_xlim()
    fp.plot_curve(fatpack.LinearEnduranceCurve(1.), ax=ax)
    np.testing.assert_allclose(ax.lines[-1].get_xdata()[[0, -1]], xlim)


def test_plot_curve_rejects_fit(ax, stainless):
    with pytest.raises(TypeError):
        fp.plot_curve(fatfit.fit_endurance_curve(stainless), ax=ax)


def test_plot_combines_several_data_sets(ax, stainless):
    other = fatfit.datasets.load_astm_e3498_nitinol()
    fp.plot_data(stainless, ax=ax, label="steel")
    fp.plot_data(other, ax=ax, label="nitinol")
    fp.plot_curve(fatfit.fit_endurance_curve(stainless).get_mean_curve(),
                  ax=ax)
    assert ax.get_legend_handles_labels()[1][:2] == ["steel", "nitinol"]
    assert ax.lines[0].get_color() != ax.lines[2].get_color()


def test_plot_fit_median_only(ax, stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    fp.plot_fit(fit, ax=ax)
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Tests", "Mean"]
    assert ax.get_legend() is not None


def test_plot_fit_design_curve(ax, stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    fp.plot_fit(fit, ax=ax, p_survival=0.95, confidence=0.75)
    labels = ax.get_legend_handles_labels()[1]
    assert labels[-1] == "Design, 95 % survival, 75 % confidence"
    design = ax.lines[-1]
    expected = fit.get_design_curve(0.95, 0.75).get_stress(
        design.get_xdata())
    np.testing.assert_allclose(design.get_ydata(), expected)
    mean = ax.lines[-2]
    assert np.all(design.get_ydata() < mean.get_ydata())


def test_plot_fit_quantile_curve_and_kwargs(ax, stainless):
    fit = fatfit.fit_endurance_curve(stainless)
    fp.plot_fit(fit, ax=ax, p_survival=0.977, legend=False,
                mean_kwargs=dict(label="fit", color="r"),
                curve_kwargs=dict(color="b"))
    labels = ax.get_legend_handles_labels()[1]
    assert labels[-2:] == ["fit", "97.7 % survival"]
    assert ax.lines[-1].get_color() == "b"
    assert ax.get_legend() is None


def test_plot_fit_weibull_label(ax, stainless):
    fit = fatfit.fit_endurance_curve(stainless, dist=__import__(
        "scipy").stats.gumbel_l)
    fp.plot_fit(fit, ax=ax)
    assert "Median" in ax.get_legend_handles_labels()[1]


def test_plot_fit_confidence_requires_p_survival(ax, stainless):
    with pytest.raises(ValueError):
        fp.plot_fit(fatfit.fit_endurance_curve(stainless), ax=ax,
                    confidence=0.75)


def test_plot_fit_walker_equivalent_matches_fatpack(ax):
    import fatpack
    data = fatfit.datasets.load_dowling_example_10_4()
    fit = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
    fp.plot_fit(fit, ax=ax)
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Sm = 0", "Sm = 69", "Sm = 138", "Sm = 207", "Mean"]
    points = np.concatenate([line.get_ydata() for line in ax.lines[:-1]])
    Seq = fatpack.find_walker_equivalent_stress(
        data.S, data.Sm, fit.params["gamma"])
    np.testing.assert_allclose(np.sort(points), np.sort(Seq))
    curve = ax.lines[-1]
    np.testing.assert_allclose(
        np.log10(curve.get_xdata()),
        fit.get_quantile_log_endurance(curve.get_ydata(), R=-1.))
    assert "Equivalent" in ax.get_ylabel()


def test_plot_fit_walker_groups_by_stress_ratio(ax):
    rng = np.random.default_rng(1)
    R = np.repeat([-1., 0., 0.5], 6)
    S = np.tile([300., 250., 200., 170., 150., 130.], 3)
    logN = 17.5 - 5 * np.log10(S) - 5 * 0.4 * np.log10(2 / (1 - R))
    data = fatfit.FatigueTestData(S, 10 ** (logN + 0.1 * rng.standard_normal(
        S.size)), R=R)
    fit = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
    fp.plot_fit(fit, ax=ax)
    assert ax.get_legend_handles_labels()[1][:3] == [
        "R = -1", "R = 0", "R = 0.5"]
