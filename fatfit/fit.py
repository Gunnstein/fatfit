"""Maximum likelihood fit of endurance curves to fatigue test data.

The fatigue life is modelled as

    log10 N = g(log10 S; theta) + E,     E ~ dist(loc, scale)

where g is the shape of the endurance curve and `dist` is a location-scale
distribution from `scipy.stats`:

    scipy.stats.norm       log-normal life (ASTM E739, ISO 12107, DNV, IIW)
    scipy.stats.gumbel_l   two-parameter Weibull life
    scipy.stats.logistic   log-logistic life

For given shape parameters theta, the detrended log-lives
log10 N - g(log10 S; theta) are an i.i.d. sample from dist(loc, scale), and
run-outs are right-censored observations of that sample. The location and
scale are therefore estimated by `dist.fit` on censored data, and the shape
parameters by maximising the resulting profile likelihood.

Fitting `scipy.stats.norm` to log10 N is the same model as fitting
`scipy.stats.lognorm` to N, with s = scale * ln(10) and
scale_lognorm = 10**loc, see `EnduranceCurveFit.get_life_distribution`.
"""
import warnings

import numpy as np
from scipy import optimize, stats
from scipy.differentiate import hessian

from . import bounds
from .data import FatigueTestData, censored_loglik
from .models import LinearModel

__all__ = ["fit_endurance_curve", "EnduranceCurveFit"]


def fit_endurance_curve(data, model=None, dist=stats.norm, **fit_kwds):
    """Fit an endurance curve to fatigue test data by maximum likelihood.

    Run-outs are right-censored observations. For each trial set of curve
    shape parameters, the location (curve intercept) and scale of the life
    distribution are estimated with `dist.fit` on the detrended censored
    data, and the shape parameters maximise the resulting profile
    likelihood.

    Arguments
    ---------
    data : FatigueTestData
    model : LinearModel, optional
        Default: LinearModel() with free slope.
    dist : scipy.stats location-scale distribution, optional
        Distribution of log10 N about the curve. Default `scipy.stats.norm`.
    **fit_kwds
        Passed on to `dist.fit`, e.g. `fscale=0.2` for a known standard
        deviation ("engineering approach" in DNV-RP-C203), or `floc` to fix
        the intercept log10 C.

    Returns
    -------
    EnduranceCurveFit

    Example
    -------
    ASTM E739 example 1, no run-outs: the least squares estimates of the
    intercept A and slope B are recovered.

    >>> import fatfit
    >>> data = fatfit.datasets.load_astm_e739_example1()
    >>> fit = fatfit.fit_endurance_curve(data)
    >>> print("A={0:.5f}, B={1:.5f}".format(fit.loc, -fit.params["m"]))
    A=-0.24474, B=-1.45144
    """
    if not isinstance(data, FatigueTestData):
        raise TypeError("data must be a FatigueTestData instance")
    model = LinearModel() if model is None else model
    free = [nm for nm in model.names if nm not in model.fixed]
    start = model.initial_guess(data)
    n_fixed = sum(k in fit_kwds for k in ("floc", "fscale"))
    if data._uncensored.size <= len(free) + 2 - n_fixed:
        raise ValueError("Too few failures for the number of parameters")

    def unpack(theta):
        p = {nm: model.fixed.get(nm, start[nm]) for nm in model.names}
        p.update(zip(free, theta))
        return p

    def profile(theta):
        p = unpack(theta)
        r = data.detrend(lambda x: model.shape(x, p))
        if n_fixed == 2:  # dist.fit refuses when nothing is free
            loc, scale = fit_kwds["floc"], fit_kwds["fscale"]
        else:
            loc, scale = dist.fit(r, **fit_kwds)
        return -censored_loglik(dist, r, loc, scale), loc, scale

    if free:
        theta0 = np.array([start[nm] for nm in free])
        res = optimize.minimize(lambda th: profile(th)[0], theta0,
                                method="Nelder-Mead",
                                options=dict(xatol=1e-6, fatol=1e-9,
                                             maxiter=4000))
        theta = res.x
    else:
        theta = np.array([])
    nll, loc, scale = profile(theta)
    return EnduranceCurveFit(data, model, dist, unpack(theta), loc, scale,
                             -nll, free, fit_kwds)


class EnduranceCurveFit:
    """Result of `fit_endurance_curve`.

    Attributes
    ----------
    params : dict
        Curve shape parameters, i.e. the inverse slope m.
    loc, scale : float
        Location (curve intercept log10 C) and scale of the distribution of
        log10 N.
    loglik : float
        Maximised log-likelihood (density of log10 N).
    n_free : int
        Number of estimated parameters (shape, loc and scale).
    std : float
        Estimated standard deviation of log10 N, see `EnduranceCurveFit.std`.
    dof : int
        Degrees of freedom of `std`.

    Example
    -------
    ASTM E739 example 1: unbiased standard deviation (E739 Eq 15) and its
    exact 95 % confidence interval.

    >>> import fatfit
    >>> fit = fatfit.fit_endurance_curve(
    ...     fatfit.datasets.load_astm_e739_example1())
    >>> print("s={0:.4f}, dof={1}".format(fit.std, fit.dof))
    s=0.1058, dof=7
    >>> print("({0:.4f}, {1:.4f})".format(*fit.get_std_confidence_interval()))
    (0.0700, 0.2153)
    """

    def __init__(self, data, model, dist, params, loc, scale, loglik, free,
                 fit_kwds):
        self.data, self.model, self.dist = data, model, dist
        self.params, self.loc, self.scale = params, loc, scale
        self.loglik = loglik
        self.free = free
        self.fit_kwds = fit_kwds
        self.n_free = len(free) + 2 - sum(
            k in fit_kwds for k in ("floc", "fscale"))

    @property
    def aic(self):
        """Akaike information criterion, for comparing models fitted to
        the same data.

        Based on the density of log10 N. To compare with AIC values based on
        the density of N in cycles (as in ASTM E3498), add
        2 * sum(ln(N_i ln 10)) over the failures.
        """
        return 2 * self.n_free - 2 * self.loglik

    # -- Scatter ------------------------------------------------------------
    @property
    def n_failures(self):
        """Number of failures (uncensored observations)."""
        return self.data._uncensored.size

    @property
    def dof(self):
        """Degrees of freedom of the standard deviation estimate.

        Number of failures minus the number of estimated curve parameters
        (slope and intercept, unless fixed). Exact only without run-outs.
        """
        return self.n_failures - (len(self.free)
                                  + ("floc" not in self.fit_kwds))

    def _complete_normal(self):
        return self.dist is stats.norm and not self.data._right.size

    @property
    def std(self):
        """Estimated standard deviation of log10 N about the curve.

        - Normal distribution and no run-outs: the unbiased estimate,
          sqrt(SSE / dof), as ASTM E739 Eq 6 and ISO 12107 Eq 18.
        - Otherwise: the maximum likelihood estimate, `dist.std(0, scale)`,
          which is biased low for small samples.
        - If the scale was fixed with `fscale`, the corresponding value.

        For the normal distribution `std` equals the scale parameter, for
        `stats.gumbel_l` it is scale * pi / sqrt(6).
        """
        std_ml = self.dist.std(0., self.scale)
        if "fscale" in self.fit_kwds or not self._complete_normal():
            return std_ml
        return std_ml * np.sqrt(self.n_failures / self.dof)

    def get_std_confidence_interval(self, confidence=0.95, method="auto"):
        """Two-sided confidence interval for the standard deviation of log10 N.

        Arguments
        ---------
        confidence : float
            Two-sided confidence level. Use 0.90 for a one-sided 95 % bound.
        method : {'auto', 'exact', 'lr'}
            'exact': chi-square interval, (dof * s**2 / sigma**2 ~ chi2(dof)),
                valid for the normal distribution without run-outs.
            'lr': likelihood ratio interval, the profile likelihood over
                the curve parameters (refits with the scale fixed). Preferred
                by ASTM E3498 when there are run-outs.
            'auto' uses 'exact' when valid and 'lr' otherwise.

        Returns
        -------
        (lower, upper) : tuple of float
        """
        if "fscale" in self.fit_kwds:
            return (float(self.std), float(self.std))
        if method == "auto":
            method = "exact" if self._complete_normal() else "lr"
        if method == "exact":
            if not self._complete_normal():
                raise ValueError("Exact interval requires the normal "
                                 "distribution and no run-outs")
            return bounds.exact_std_interval(self, confidence)
        if method == "lr":
            return bounds.lr_std_interval(self, confidence)
        raise ValueError("Unknown method '{0}'".format(method))

    # -- Curves -------------------------------------------------------------
    def get_quantile_log_endurance(self, S, p_survival=0.5):
        """Return log10 N with survival probability `p_survival` at S."""
        x = np.log10(np.asarray(S, dtype=float))
        return (self.model.shape(x, self.params)
                + self.dist.ppf(1. - p_survival, self.loc, self.scale))

    def get_quantile_curve(self, p_survival=0.5, Nc=2e6):
        """Return the `p_survival` quantile curve as a fatpack curve.

        p_survival=0.5 gives the median curve (the mean curve for
        `scipy.stats.norm`), and p_survival=stats.norm.cdf(2) = 0.977 gives
        the mean minus two standard deviations curve of DNV-RP-C203.
        Statistical uncertainty is not included, see `get_design_curve`.
        """
        loc_p = self.dist.ppf(1. - p_survival, self.loc, self.scale)
        return self.model.get_endurance_curve(loc_p, self.params, Nc)

    def get_mean_curve(self, Nc=2e6):
        """Return the median curve (= mean of log10 N for normal dist)."""
        return self.get_quantile_curve(0.5, Nc)

    def get_life_distribution(self, S):
        """Frozen distribution of the fatigue life N at stress range S.

        For `scipy.stats.norm` this is the equivalent `scipy.stats.lognorm`,
        otherwise the distribution of log10 N is returned.
        """
        mu = self.model.shape(np.log10(S), self.params) + self.loc
        if self.dist is stats.norm:
            return stats.lognorm(self.scale * np.log(10), scale=10 ** mu)
        return self.dist(loc=mu, scale=self.scale)

    # -- Statistical uncertainty -----------------------------------------
    def _full_names(self):
        names = list(self.free)
        if "floc" not in self.fit_kwds:
            names.append("loc")
        if "fscale" not in self.fit_kwds:
            names.append("logscale")
        return names

    def _theta(self, names):
        return np.array([self.params[nm] if nm in self.params else
                         (self.loc if nm == "loc" else np.log(self.scale))
                         for nm in names])

    def _quantile_at(self, x, values, names, p_survival):
        p = dict(self.params)
        loc, scale = self.loc, self.scale
        for nm, v in zip(names, values):
            if nm == "loc":
                loc = v
            elif nm == "logscale":
                scale = np.exp(v)
            else:
                p[nm] = v
        return (self.model.shape(x, p)
                + self.dist.ppf(1. - p_survival, loc, scale)), p, loc, scale

    def get_covariance(self):
        """Asymptotic covariance of the estimated parameters.

        Inverse of the observed information, i.e. the Hessian of the
        negative censored log-likelihood at the maximum likelihood estimate,
        computed with `scipy.differentiate.hessian`. The scale enters as
        log(scale).

        Returns
        -------
        cov : 2darray
        names : list of str
            Parameter names in the order of `cov`.
        """
        names = self._full_names()
        theta = self._theta(names)

        def nll(th):
            _, p, loc, scale = self._quantile_at(0., th, names, 0.5)
            r = self.data.detrend(lambda x: self.model.shape(x, p))
            return -censored_loglik(self.dist, r, loc, scale)

        def nll_vectorized(th):
            # hessian evaluates f at many points at once: th has shape
            # (n_params, ...) and the result has shape (...)
            out = np.empty(th.shape[1:])
            for idx in np.ndindex(out.shape):
                out[idx] = nll(th[(slice(None),) + idx])
            return out

        res = hessian(nll_vectorized, theta, initial_step=0.1)
        # Judge convergence relative to the size of the whole matrix: some
        # elements are zero analytically (e.g. loc-scale cross terms without
        # run-outs), where scipy's default relative tolerance cannot be met.
        tol = 1e-6 * (np.abs(res.ddf).max() + np.abs(res.ddf))
        if not np.all(res.error <= tol):
            warnings.warn("Hessian did not converge to the requested "
                          "tolerance, the covariance may be inaccurate")
        return np.linalg.inv(res.ddf), names

    def get_design_log_endurance(self, S, p_survival=0.95, confidence=0.75,
                                 method="auto", n_boot=200, seed=None):
        """Lower confidence bound on the `p_survival` quantile of log10 N.

        Arguments
        ---------
        S : float or 1darray
            Stress ranges.
        p_survival, confidence : float
            IIW uses p_survival=0.95, confidence=0.75.
        method : {'auto', 'exact', 'wald', 'bootstrap'}
            'exact': noncentral t tolerance limit (Owen), valid for the
                normal distribution, a linear model and no run-outs.
            'wald': delta method on the observed information.
            'bootstrap': parametric bootstrap, refits `n_boot` simulated
                test series censored at the run-out limits of the tests.
            'auto' uses 'exact' when valid and 'wald' otherwise.
        """
        x = np.log10(np.atleast_1d(np.asarray(S, dtype=float)))
        exact_ok = (self._complete_normal()
                    and isinstance(self.model, LinearModel)
                    and not self.fit_kwds)
        if method == "auto":
            method = "exact" if exact_ok else "wald"
        if method == "exact":
            if not exact_ok:
                raise ValueError("Exact limit requires norm, LinearModel, "
                                 "no run-outs and no fixed loc/scale")
            return bounds.exact_limit(self, x, p_survival, confidence)
        if method == "wald":
            return bounds.wald_limit(self, x, p_survival, confidence)
        if method == "bootstrap":
            return bounds.bootstrap_limit(self, x, p_survival, confidence,
                                          n_boot, seed)
        raise ValueError("Unknown method '{0}'".format(method))

    def get_design_curve(self, p_survival=0.95, confidence=0.75, S_ref=None,
                         method="auto", Nc=2e6, **kwds):
        """Design curve parallel to the mean curve.

        The curve is shifted in log10 N so that it passes through the lower
        confidence bound of the `p_survival` quantile at `S_ref` (default:
        the geometric mean of the stress ranges of the failures, as in IIW).
        IIW uses p_survival=0.95, confidence=0.75.

        Returns
        -------
        fatpack.LinearEnduranceCurve
        """
        if S_ref is None:
            S_ref = 10 ** np.log10(self.data.S_uncensored).mean()
        yd = self.get_design_log_endurance(S_ref, p_survival, confidence,
                                           method, **kwds)[0]
        shift = self.get_quantile_log_endurance(S_ref, 0.5) - yd
        loc_d = self.dist.ppf(0.5, self.loc, self.scale) - shift
        return self.model.get_endurance_curve(loc_d, self.params, Nc)
