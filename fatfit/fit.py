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
from .data import (FatigueTestData, censored_loglik,
                   stress_ratio_from_mean_stress)
from .models import LinearModel

__all__ = ["fit_endurance_curve", "EnduranceCurveFit"]


def fit_endurance_curve(data, model=None, dist=stats.norm,
                        check_mean_stress=True, _quiet=False, **fit_kwds):
    """Fit an endurance curve to fatigue test data by maximum likelihood.

    Run-outs are right-censored observations. For each trial set of curve
    shape parameters, the location (curve intercept) and scale of the life
    distribution are estimated with `dist.fit` on the detrended censored
    data, and the shape parameters maximise the resulting profile
    likelihood.

    Arguments
    ---------
    data : FatigueTestData
    model : LinearModel or WalkerModel, optional
        Default: LinearModel() with free slope.
    dist : scipy.stats location-scale distribution, optional
        Distribution of log10 N about the curve. Default `scipy.stats.norm`.
    check_mean_stress : bool, optional
        Issue a `MixedMeanStressWarning` if the data contain more than one
        stress ratio R or mean stress Sm, see
        `FatigueTestData.check_mean_stress`. Not done for models that
        account for mean stress (WalkerModel).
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
    intercept A and slope B are recovered. E739 uses the amplitude,
    log N = A + B log(Sa), so A = log C - m log 2 with S = 2 Sa.

    >>> import numpy as np
    >>> import fatfit
    >>> data = fatfit.datasets.load_astm_e739_example1()
    >>> fit = fatfit.fit_endurance_curve(data)
    >>> A = fit.loc - fit.params["m"] * np.log10(2.)
    >>> print("A={0:.5f}, B={1:.5f}".format(A, -fit.params["m"]))
    A=-0.24474, B=-1.45144
    """
    if not isinstance(data, FatigueTestData):
        raise TypeError("data must be a FatigueTestData instance")
    model = LinearModel() if model is None else model
    if check_mean_stress and not _quiet and not model.uses_mean_stress:
        data.check_mean_stress(stacklevel=2)
    free = [nm for nm in model.names if nm not in model.fixed]
    covariates = model.get_covariates(data)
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
        r = data.detrend(lambda x, **cov: model.shape(x, p, **cov),
                         covariates)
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
    params = unpack(theta)
    if not _quiet:
        model.validate(params)
    return EnduranceCurveFit(data, model, dist, params, loc, scale,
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
    rsquared : float
        Coefficient of determination of log10 N, see
        `EnduranceCurveFit.rsquared`.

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

    # -- Goodness of fit ----------------------------------------------------
    def _null_fit(self):
        """Intercept-only fit (horizontal curve) with the same distribution.

        Used as the reference model of `rsquared`. The stress range and any
        mean stress covariates are ignored, a fixed scale (`fscale`) is kept
        and a fixed intercept (`floc`) is released.
        """
        kwds = {k: v for k, v in self.fit_kwds.items() if k != "floc"}
        return fit_endurance_curve(self.data, LinearModel(m=0.),
                                   dist=self.dist, check_mean_stress=False,
                                   _quiet=True, **kwds)

    @property
    def rsquared(self):
        r"""Coefficient of determination of log10 N, R**2.

        The fraction of the variation in log10 N that is explained by the
        endurance curve, i.e. by the stress range and, for `WalkerModel`,
        the stress ratio. Two definitions are used:

        **Normal distribution and no run-outs** -- the ordinary
        least squares coefficient of determination

            R**2 = 1 - SSE / SST,

        where SSE = sum((log10 N_i - yhat_i)**2) is the sum of squared
        residuals about the fitted mean curve and
        SST = sum((log10 N_i - mean(log10 N))**2) the total sum of squares.
        For `LinearModel` this is the squared correlation coefficient
        between log10 S and log10 N.

        **Run-outs or another distribution** -- the likelihood ratio
        (Cox-Snell or Maddala) generalised coefficient of determination

            R**2 = 1 - exp(-2 (loglik - loglik_0) / n),

        where loglik_0 is the maximised log-likelihood of the intercept-only
        model (a horizontal curve, slope m = 0, same distribution) and n the
        number of specimens, failures and run-outs. The run-outs enter
        through the censored likelihood, so no information is discarded.
        For the normal distribution without run-outs the two definitions are
        identical, because the ratio of the maximum likelihood variances is
        exp(-2 (loglik - loglik_0) / n) = SSE / SST (Magee 1990). The value
        lies in [0, 1) when the curve parameters are estimated, and
        increases when the curve explains more of the data; it is not a
        fraction of explained variance in the strict sense when there are
        run-outs. With a fixed slope, e.g. `LinearModel(m=3)`, R**2 is
        negative if the curve fits worse than a horizontal line.

        McFadden's pseudo R**2, 1 - loglik / loglik_0, is deliberately not
        used: for a continuous response the log-likelihoods may be positive
        (the scale of log10 N is small), which makes the ratio meaningless.
        Nagelkerke's (1991) rescaling is not needed either, because the
        upper bound of the Cox-Snell R**2 is 1 for continuous data.

        Interpretation
        --------------
        R**2 is a descriptive measure only, and not a measure of the
        quality of an endurance curve. It depends strongly on the spread of
        the test levels: the same scatter gives a larger R**2 when the tests
        cover a wider range of lives (Draper and Smith 1998, Kvalseth 1985).
        If the tests are spread evenly over L decades of life and the
        standard deviation of log10 N about the curve is s, then

            R**2 ~ (L**2 / 12) / (L**2 / 12 + s**2).

        ======  ===========  ===========  ===========
        s       L = 1        L = 2        L = 3
        ======  ===========  ===========  ===========
        0.10    0.89         0.97         0.99
        0.20    0.68         0.89         0.95
        0.30    0.48         0.79         0.89
        ======  ===========  ===========  ===========

        Standard deviations of log10 N around 0.15-0.25 are typical for
        welded joints (Hobbacher 2016), and for a test series covering
        about two decades of life an R**2 of 0.85-0.97 is therefore normal.
        As a rough guide:

        - R**2 > 0.9: the stress range explains most of the variation, as
          expected for a test series spanning two decades or more.
        - 0.7 < R**2 < 0.9: common when the stress levels are close
          together or the scatter is large; check `std` and the
          confidence interval of the slope (`get_covariance`).
        - R**2 < 0.7: the data are dominated by scatter or cover too narrow
          a range of stresses to determine the slope; consider fixing the
          slope, e.g. `LinearModel(m=3)` as in EN 1993-1-9.

        The fatigue standards (ASTM E739, ISO 12107, ASTM E3498,
        EN 1993-1-9) describe the fit by the standard deviation and the
        confidence or tolerance bounds rather than by R**2. Use `std` to
        judge the scatter, `aic` to compare models or distributions fitted
        to the same data, and the F-test of ASTM E739 to check linearity.
        For the normal distribution without run-outs the t-statistic for
        a non-zero slope follows from R**2 as
        t**2 = R**2 * dof / (1 - R**2), and the adjusted coefficient of
        determination is 1 - (1 - R**2) (n - 1) / dof.

        References
        ----------
        Cox, D.R. and Snell, E.J. (1989). Analysis of binary data, 2nd ed.
            Chapman and Hall, London.
        Draper, N.R. and Smith, H. (1998). Applied regression analysis,
            3rd ed. Wiley, New York. Section 1.4.
        Hobbacher, A.F. (2016). Recommendations for fatigue design of welded
            joints and components, IIW document XIII-2460-13. Springer.
        Kvalseth, T.O. (1985). Cautionary note about R**2. The American
            Statistician 39(4), 279-285.
        Maddala, G.S. (1983). Limited-dependent and qualitative variables in
            econometrics. Cambridge University Press.
        Magee, L. (1990). R**2 measures based on Wald and likelihood ratio
            joint significance tests. The American Statistician 44(3),
            250-253.
        Nagelkerke, N.J.D. (1991). A note on a general definition of the
            coefficient of determination. Biometrika 78(3), 691-692.

        Examples
        --------
        ASTM E739 example 1, no run-outs: the squared correlation between
        log10 S and log10 N.

        >>> import fatfit
        >>> fit = fatfit.fit_endurance_curve(
        ...     fatfit.datasets.load_astm_e739_example1())
        >>> print("{0:.4f}".format(fit.rsquared))
        0.9861

        Dowling (2013) example 10.4 with the Walker model, where the stress
        range and the mean stress together explain the variation in life.

        >>> fit = fatfit.fit_endurance_curve(
        ...     fatfit.datasets.load_dowling_example_10_4(),
        ...     fatfit.WalkerModel())
        >>> print("{0:.4f}".format(fit.rsquared))
        0.9456

        ASTM E3498 stainless steel with run-outs: the generalised R**2.

        >>> fit = fatfit.fit_endurance_curve(
        ...     fatfit.datasets.load_astm_e3498_stainless_steel())
        >>> print("{0:.4f}".format(fit.rsquared))
        0.9418
        """
        if self._complete_normal() and not self.fit_kwds:
            d = self.data
            y = d._uncensored                       # log10 N of failures
            R = None if d.R is None else d.R_uncensored
            yhat = self.get_quantile_log_endurance(d.S_uncensored, 0.5, R=R)
            return float(1. - np.sum((y - yhat)**2)
                         / np.sum((y - y.mean())**2))
        null = self._null_fit()
        n = len(self.data)
        return float(-np.expm1(-2. * (self.loglik - null.loglik) / n))

    # -- Curves -------------------------------------------------------------
    def _cov_at(self, S, R=None, Sm=None):
        if R is None and Sm is not None:
            S = np.asarray(S, dtype=float)
            R = stress_ratio_from_mean_stress(S / 2., Sm)
        if R is None:
            return self.model.get_covariates_at(S)
        return self.model.get_covariates_at(S, R=R)

    def get_quantile_log_endurance(self, S, p_survival=0.5, R=None, Sm=None):
        """Return log10 N with survival probability `p_survival` at S.

        For models that account for mean stress (WalkerModel), give the
        stress ratio R or mean stress Sm; the default is R = -1.
        """
        S = np.asarray(S, dtype=float)
        cov = self._cov_at(S, R, Sm)
        return (self.model.shape(np.log10(S), self.params, **cov)
                + self.dist.ppf(1. - p_survival, self.loc, self.scale))

    def get_quantile_curve(self, p_survival=0.5, Nc=2e6):
        """Return the `p_survival` quantile curve as a fatpack curve.

        p_survival=0.5 gives the median curve (the mean curve for
        `scipy.stats.norm`), and p_survival=stats.norm.cdf(2) = 0.977 gives
        the mean minus two standard deviations curve of DNV-RP-C203.
        Statistical uncertainty is not included, see `get_design_curve`.
        For WalkerModel the curve is for R = -1 (zero mean stress).
        """
        loc_p = self.dist.ppf(1. - p_survival, self.loc, self.scale)
        return self.model.get_endurance_curve(loc_p, self.params, Nc)

    def get_mean_curve(self, Nc=2e6):
        """Return the median curve (= mean of log10 N for normal dist)."""
        return self.get_quantile_curve(0.5, Nc)

    def get_life_distribution(self, S, R=None, Sm=None):
        """Frozen distribution of the fatigue life N at stress range S.

        For `scipy.stats.norm` this is the equivalent `scipy.stats.lognorm`,
        otherwise the distribution of log10 N is returned.
        """
        mu = self.get_quantile_log_endurance(S, 0.5, R, Sm) \
            - self.dist.median(self.loc, self.scale) + self.loc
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

    def _quantile_at(self, x, values, names, p_survival, cov=None):
        p = dict(self.params)
        loc, scale = self.loc, self.scale
        for nm, v in zip(names, values):
            if nm == "loc":
                loc = v
            elif nm == "logscale":
                scale = np.exp(v)
            else:
                p[nm] = v
        q = None
        if cov is not None:
            q = (self.model.shape(x, p, **cov)
                 + self.dist.ppf(1. - p_survival, loc, scale))
        return q, p, loc, scale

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
        covariates = self.model.get_covariates(self.data)

        def nll(th):
            _, p, loc, scale = self._quantile_at(None, th, names, 0.5)
            r = self.data.detrend(
                lambda x, **cov: self.model.shape(x, p, **cov), covariates)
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
                                 method="auto", n_boot=200, seed=None,
                                 R=None, Sm=None):
        """Lower confidence bound on the `p_survival` quantile of log10 N.

        Arguments
        ---------
        S : float or 1darray
            Stress ranges.
        p_survival, confidence : float
            IIW uses p_survival=0.95, confidence=0.75.
        method : {'auto', 'exact', 'wald', 'bootstrap'}
            'exact': noncentral t tolerance limit (Owen), valid for the
                normal distribution and no run-outs.
            'wald': delta method on the observed information.
            'bootstrap': parametric bootstrap, refits `n_boot` simulated
                test series censored at the run-out limits of the tests.
            'auto' uses 'exact' when valid and 'wald' otherwise.
        R, Sm : float or 1darray, optional
            Stress ratio or mean stress, for WalkerModel (default R = -1).
        """
        S = np.atleast_1d(np.asarray(S, dtype=float))
        return self._design_log_endurance(
            np.log10(S), self._cov_at(S, R, Sm), p_survival, confidence,
            method, n_boot, seed)

    def _design_log_endurance(self, x, cov, p_survival, confidence, method,
                              n_boot=200, seed=None):
        exact_ok = self._complete_normal() and not self.fit_kwds
        if method == "auto":
            method = "exact" if exact_ok else "wald"
        if method == "exact":
            if not exact_ok:
                raise ValueError("Exact limit requires the normal "
                                 "distribution, no run-outs and no fixed "
                                 "loc/scale")
            return bounds.exact_limit(self, x, cov, p_survival, confidence)
        if method == "wald":
            return bounds.wald_limit(self, x, cov, p_survival, confidence)
        if method == "bootstrap":
            return bounds.bootstrap_limit(self, x, cov, p_survival,
                                          confidence, n_boot, seed)
        raise ValueError("Unknown method '{0}'".format(method))

    def get_design_curve(self, p_survival=0.95, confidence=0.75, S_ref=None,
                         method="auto", Nc=2e6, R_ref=None, **kwds):
        """Design curve parallel to the mean curve.

        The curve is shifted in log10 N so that it passes through the lower
        confidence bound of the `p_survival` quantile at `S_ref` (default:
        the geometric mean of the stress ranges of the failures, as in IIW).
        IIW uses p_survival=0.95, confidence=0.75.

        For WalkerModel the returned curve is for R = -1, and the shift is
        evaluated at stress ratio `R_ref` (default: the centroid of the
        failures in u = log10(2 / (1 - R))).

        Returns
        -------
        fatpack.LinearEnduranceCurve
        """
        if S_ref is None:
            S_ref = 10 ** np.log10(self.data.S_uncensored).mean()
        S_ref = np.atleast_1d(np.asarray(S_ref, dtype=float))
        if R_ref is None and self.model.uses_mean_stress:
            n = self.n_failures
            cov = {k: np.full(S_ref.shape, v[:n].mean())
                   for k, v in self.model.get_covariates(self.data).items()}
        else:
            cov = self._cov_at(S_ref, R=R_ref)
        x = np.log10(S_ref)
        yd = self._design_log_endurance(x, cov, p_survival, confidence,
                                        method, **kwds)[0]
        q50 = (self.model.shape(x, self.params, **cov)
               + self.dist.ppf(0.5, self.loc, self.scale))[0]
        loc_d = self.dist.ppf(0.5, self.loc, self.scale) - (q50 - yd)
        return self.model.get_endurance_curve(loc_d, self.params, Nc)
