"""Plotting of fatigue test data and fitted endurance curves.

The functions draw on a matplotlib `Axes` and return it, so data sets and
curves can be combined freely in one figure::

    import fatfit
    import fatfit.plotting as fp
    import fatpack

    data = fatfit.datasets.load_astm_e3498_stainless_steel()
    fit = fatfit.fit_endurance_curve(data)

    # Data, median curve and design curve in one call
    ax = fp.plot_fit(fit, p_survival=0.95, confidence=0.75)

    # or piece by piece, with any fatpack endurance curve
    ax = fp.plot_data(data, label="Tests")
    fp.plot_curve(fit.get_mean_curve(), ax=ax, label="Mean")
    fp.plot_curve(fit.get_design_curve(0.95, 0.75), ax=ax, ls="--",
                  label="Design")
    fp.plot_curve(fatpack.TriLinearEnduranceCurve(71), ax=ax, ls=":",
                  label="EC3 detail category 71")
    ax.legend()

The number of cycles N is on the horizontal axis and the stress range S on
the vertical axis, both logarithmic, as in EN 1993-1-9 and the IIW
recommendations. Run-outs are drawn as open markers with an arrow pointing
towards longer lives.

matplotlib is only imported when a function is called, and is not a
dependency of fatfit; install it with ``pip install fatfit[plot]``.
"""
import numpy as np

from .data import FatigueTestData

__all__ = ["plot_data", "plot_curve", "plot_fit"]


def _plain_log_formatter(minor):
    """Log axis formatter with plain numbers (0.6, 200) instead of 6e-01.

    matplotlib's LogFormatter decides which (minor) ticks to label; the
    labels it keeps are written in general format.
    """
    from matplotlib.ticker import LogFormatter

    class PlainLogFormatter(LogFormatter):
        def __call__(self, x, pos=None):
            label = super().__call__(x, pos)
            return "{0:g}".format(x) if label else ""

    if minor:
        return PlainLogFormatter(labelOnlyBase=False,
                                 minor_thresholds=(2, 0.5))
    return PlainLogFormatter(labelOnlyBase=False)


def _get_axes(ax):
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:                          # pragma: no cover
        raise ImportError("Plotting requires matplotlib, install it with "
                          "'pip install matplotlib'") from err
    if ax is None:
        ax = plt.gca()
    ax.set_xscale("log")
    if ax.get_yscale() != "log":
        # Stress ranges usually span less than a decade: label the stress
        # axis with plain numbers, including the minor ticks.
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(_plain_log_formatter(minor=False))
        ax.yaxis.set_minor_formatter(_plain_log_formatter(minor=True))
    if not ax.get_xlabel():
        ax.set_xlabel("Number of cycles N")
    if not ax.get_ylabel():
        ax.set_ylabel("Stress range S")
    return ax


def _scatter(ax, S, N, runout, color, marker, markersize, arrow_length,
             label, **kwargs):
    """Draw failures (filled) and run-outs (open with arrow) in one colour.

    Failures are drawn first and run-outs take their colour, so that a
    colour from the axes' property cycle is used when `color` is None.
    """
    style = dict(ls="none", marker=marker, ms=markersize, **kwargs)
    if color is not None:
        style["color"] = color
    fail = ~runout
    handle = None
    if fail.any():
        handle, = ax.plot(N[fail], S[fail], label=label, **style)
        style["color"] = handle.get_color()
        label = None
    if runout.any():
        h, = ax.plot(N[runout], S[runout], mfc="none", label=label, **style)
        handle = handle or h
        c = h.get_color()
        tip = N[runout] * arrow_length
        for n0, n1, s in zip(N[runout], tip, S[runout]):
            ax.annotate("", xy=(n1, s), xytext=(n0, s),
                        arrowprops=dict(arrowstyle="->", color=c,
                                        shrinkA=0.5 * markersize,
                                        shrinkB=0))
        ax.update_datalim(np.column_stack([tip, S[runout]]))
        ax.autoscale_view()
    return handle


def plot_data(data, ax=None, by=None, decimals=3, color=None, marker="o",
              markersize=6., arrow_length=1.6, label=None, **kwargs):
    """Plot fatigue test data: failures filled, run-outs open with an arrow.

    Arguments
    ---------
    data : FatigueTestData
    ax : matplotlib.axes.Axes, optional
        Axes to draw on, default the current axes.
    by : {None, 'R', 'Sm'}
        Draw each stress ratio or mean stress level in its own colour, with
        a legend entry "R = ..." or "Sm = ...".
    decimals : int
        Rounding of the levels when `by` is given, see
        `FatigueTestData.split_by`.
    color, marker, markersize : optional
        Marker style. `color` is ignored when `by` is given.
    arrow_length : float
        Length of the run-out arrows as a factor on N.
    label : str, optional
        Legend label, ignored when `by` is given.
    **kwargs
        Passed on to `matplotlib.axes.Axes.plot`.

    Returns
    -------
    matplotlib.axes.Axes

    Example
    -------
    >>> import fatfit, fatfit.plotting as fp
    >>> data = fatfit.datasets.load_dowling_example_10_4()
    >>> ax = fp.plot_data(data, by="Sm")              # doctest: +SKIP
    >>> ax.legend()                                   # doctest: +SKIP
    """
    if not isinstance(data, FatigueTestData):
        raise TypeError("data must be a FatigueTestData instance")
    ax = _get_axes(ax)
    if by is None:
        _scatter(ax, data.S, data.N, data.runout, color, marker, markersize,
                 arrow_length, label, **kwargs)
        return ax
    for level, d in data.split_by(by, decimals).items():
        _scatter(ax, d.S, d.N, d.runout, None, marker, markersize,
                 arrow_length, "{0} = {1:g}".format(by, level), **kwargs)
    return ax


def _n_grid(ax, N_range, n):
    if N_range is None:
        N_range = ax.get_xlim() if ax.has_data() else (1e4, 1e8)
    return np.logspace(np.log10(N_range[0]), np.log10(N_range[1]), n)


def plot_curve(curve, ax=None, N_range=None, n=200, **kwargs):
    """Plot a fatpack endurance curve.

    Arguments
    ---------
    curve : fatpack endurance curve
        Any object with a `get_stress(N)` method, e.g.
        `fatpack.LinearEnduranceCurve`, `fatpack.TriLinearEnduranceCurve`
        or the curves returned by `EnduranceCurveFit.get_mean_curve`,
        `get_quantile_curve` and `get_design_curve`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on, default the current axes.
    N_range : (float, float), optional
        Range of cycles spanned by the curve. Default the current limits
        of the horizontal axis if the axes hold data, otherwise 1e4 to 1e8.
    n : int
        Number of points on the curve.
    **kwargs
        Passed on to `matplotlib.axes.Axes.plot`, e.g. color, ls, label.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    The curve is evaluated as S = curve.get_stress(N) over N, so that a
    constant amplitude fatigue limit or cut-off limit is drawn as a
    horizontal line.

    Example
    -------
    >>> import fatpack, fatfit.plotting as fp
    >>> curve = fatpack.TriLinearEnduranceCurve(71)
    >>> ax = fp.plot_curve(curve, N_range=(1e4, 1e9))  # doctest: +SKIP
    """
    if not hasattr(curve, "get_stress"):
        raise TypeError("curve must be a fatpack endurance curve, use "
                        "e.g. fit.get_mean_curve() or plot_fit(fit)")
    ax = _get_axes(ax)
    N = _n_grid(ax, N_range, n)
    ax.plot(N, np.asarray(curve.get_stress(N), dtype=float), **kwargs)
    return ax


def _equivalent_stress(d, gamma):
    """Walker equivalent stress range at R = -1."""
    return d.S * (2. / (1. - d.R)) ** (1. - gamma)


def _percent(p):
    return "{0:g} %".format(round(100. * p, 1))


def plot_fit(fit, ax=None, p_survival=None, confidence=None, method="auto",
             S_ref=None, by=None, decimals=3, N_range=None, legend=True,
             data_kwargs=None, mean_kwargs=None, curve_kwargs=None):
    """Plot test data with the fitted median curve, and a design curve.

    Draws all specimens (`plot_data`) and the median curve. If `p_survival`
    is given, the `p_survival` quantile curve is drawn as well, and if also
    `confidence` is given, the design curve
    (`EnduranceCurveFit.get_design_curve`) instead.

    For a fit with `WalkerModel`, the specimens are drawn at their Walker
    equivalent stress range at R = -1,

        S_eq = S * (2 / (1 - R))**(1 - gamma),

    with the fitted (or fixed) gamma, together with the curves for R = -1.
    If the mean stress correction is adequate, all stress ratios scatter
    around the same curve. S_eq equals
    `fatpack.find_walker_equivalent_stress(S, Sm, gamma)`.

    Arguments
    ---------
    fit : EnduranceCurveFit
    ax : matplotlib.axes.Axes, optional
        Axes to draw on, default the current axes.
    p_survival : float, optional
        Survival probability of the second curve, e.g. 0.95 (IIW) or
        stats.norm.cdf(2) = 0.977 (mean minus two standard deviations).
    confidence : float, optional
        Confidence level of the design curve, e.g. 0.75 (IIW, EN 1993-1-9).
        Requires `p_survival`.
    method, S_ref
        Passed on to `EnduranceCurveFit.get_design_curve`.
    by : {None, 'R', 'Sm'}
        Colour the specimens by stress ratio or mean stress level. Default
        for a Walker fit: whichever of R and Sm has fewer distinct levels,
        otherwise None.
    decimals : int
        Rounding of the levels, see `FatigueTestData.split_by`.
    N_range : (float, float), optional
        Range of cycles spanned by the curves, default the range of the
        tests.
    legend : bool
        Add a legend.
    data_kwargs, mean_kwargs, curve_kwargs : dict, optional
        Passed on to `plot_data` and to `plot_curve` for the median and the
        second curve. Use e.g. ``mean_kwargs=dict(label="Fit")``.

    Returns
    -------
    matplotlib.axes.Axes

    Example
    -------
    >>> import fatfit, fatfit.plotting as fp
    >>> fit = fatfit.fit_endurance_curve(
    ...     fatfit.datasets.load_astm_e3498_stainless_steel())
    >>> ax = fp.plot_fit(fit, p_survival=0.95,
    ...                  confidence=0.75)               # doctest: +SKIP
    """
    if confidence is not None and p_survival is None:
        raise ValueError("A design curve requires both p_survival and "
                         "confidence")
    walker = "gamma" in fit.model.names
    if by is None and walker:
        # Group by whichever of R and Sm was held constant per test level
        by = min(("R", "Sm"),
                 key=lambda name: len(fit.data.get_levels(name, decimals)))
    ax = _get_axes(ax)
    data = fit.data
    dkw = dict(data_kwargs or {})

    # Data
    if walker:
        gamma = fit.params["gamma"]
        if ax.get_ylabel() == "Stress range S":
            ax.set_ylabel("Equivalent stress range S (R = -1)")
        groups = ({None: data} if by is None
                  else data.split_by(by, decimals))
        marker = dkw.pop("marker", "o")
        markersize = dkw.pop("markersize", 6.)
        arrow_length = dkw.pop("arrow_length", 1.6)
        color = dkw.pop("color", None) if by is None else None
        label = dkw.pop("label", "Tests")
        for level, d in groups.items():
            _scatter(ax, _equivalent_stress(d, gamma), d.N, d.runout, color,
                     marker, markersize, arrow_length,
                     label if level is None
                     else "{0} = {1:g}".format(by, level), **dkw)
    else:
        if by is None:
            dkw.setdefault("label", "Tests")
        plot_data(data, ax=ax, by=by, decimals=decimals, **dkw)

    # Curves
    if N_range is None:
        logN = np.log10(data.N)
        N_range = (10 ** (logN.min() - 0.1), 10 ** (logN.max() + 0.1))
    mkw = dict(color="k", label="Mean" if fit.dist.name == "norm"
               else "Median")
    mkw.update(mean_kwargs or {})
    plot_curve(fit.get_mean_curve(), ax=ax, N_range=N_range, **mkw)
    if p_survival is not None:
        if confidence is None:
            curve = fit.get_quantile_curve(p_survival)
            label = "{0} survival".format(_percent(p_survival))
        else:
            curve = fit.get_design_curve(p_survival, confidence,
                                         S_ref=S_ref, method=method)
            label = "Design, {0} survival, {1} confidence".format(
                _percent(p_survival), _percent(confidence))
        ckw = dict(color="k", ls="--", label=label)
        ckw.update(curve_kwargs or {})
        plot_curve(curve, ax=ax, N_range=N_range, **ckw)
    if legend:
        ax.legend()
    return ax
