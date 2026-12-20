"""Statistical bounds: tolerance limits, Wald and bootstrap bounds, and
confidence intervals for the standard deviation.

The functions taking a `fit` argument are used by `EnduranceCurveFit`;
call them through its methods.
"""
import numpy as np
from scipy import optimize, stats

from .data import FatigueTestData

__all__ = ["tolerance_factor"]


def tolerance_factor(n_eff, dof, p_survival=0.95, confidence=0.75):
    """Return the one-sided tolerance factor k for a normal quantile.

    The lower bound `mean - k * s` is, with probability `confidence`, below
    the `p_survival` quantile. Uses the exact noncentral t distribution
    (Owen 1968), k = t'_confidence(dof, z_p sqrt(n_eff)) / sqrt(n_eff),
    which gives the values of ISO 12107 Table B.1 when n_eff = dof + 1.

    Arguments
    ---------
    n_eff : float or ndarray
        Effective sample size: n for a sample mean, or
        1 / (1/n + (x - xbar)**2 / Sxx) for a regression line at x.
    dof : int
        Degrees of freedom of the standard deviation estimate.
    p_survival : float
        Probability of survival, e.g. 0.95.
    confidence : float
        Confidence level, e.g. 0.75.

    Example
    -------
    ISO 12107 Table B.1, P = 10 %, 1 - alpha = 95 %, v = 6:

    >>> from fatfit import tolerance_factor
    >>> print("{0:.3f}".format(tolerance_factor(7, 6, 0.90, 0.95)))
    2.755
    """
    n_eff = np.asarray(n_eff, dtype=float)
    zp = stats.norm.ppf(p_survival)
    return stats.nct.ppf(confidence, dof, zp * np.sqrt(n_eff)) / np.sqrt(n_eff)


# -- Design limits (lower confidence bounds on a quantile of log10 N) -------
def exact_limit(fit, x, cov, p_survival, confidence):
    """Exact tolerance limit, normal distribution without run-outs.

    For a model that is linear in its free parameters with design matrix X
    (from `model.design_matrix`), the effective sample size at a point with
    design row x0 is n_eff = 1 / (x0' (X'X)^-1 x0), and dof = n - p.
    For the linear model with free slope this is
    1 / (1/n + (x - xbar)**2 / Sxx).
    """
    model, d = fit.model, fit.data
    n = fit.n_failures
    data_cov = {k: v[:n] for k, v in model.get_covariates(d).items()}
    X = model.design_matrix(np.log10(d.S_uncensored), fit.params, **data_cov)
    X0 = model.design_matrix(x, fit.params, **cov)
    XtX_inv = np.linalg.inv(X.T @ X)
    n_eff = 1. / np.einsum("ij,jk,ik->i", X0, XtX_inv, X0)
    k = tolerance_factor(n_eff, fit.dof, p_survival, confidence)
    q50 = model.shape(x, fit.params, **cov) + fit.loc
    return q50 - k * fit.std


def wald_limit(fit, x, cov, p_survival, confidence):
    """Wald bound from the delta method on the observed information."""
    covariance, names = fit.get_covariance()
    theta = fit._theta(names)
    q0 = fit._quantile_at(x, theta, names, p_survival, cov)[0]
    G = np.zeros((x.size, theta.size))
    for j in range(theta.size):
        h = 1e-6 * max(1., abs(theta[j]))
        th = theta.copy()
        th[j] += h
        G[:, j] = (fit._quantile_at(x, th, names, p_survival, cov)[0]
                   - q0) / h
    sd = np.sqrt(np.einsum("ij,jk,ik->i", G, covariance, G))
    return q0 - stats.norm.ppf(confidence) * sd


def bootstrap_limit(fit, x, cov, p_survival, confidence, n_boot=200,
                    seed=None):
    """Parametric bootstrap bound.

    Simulates `n_boot` test series at the tested stress ranges (and stress
    ratios) from the fitted model, censored at the run-out limit of each
    specimen (failed specimens at the largest run-out limit), refits each
    with the same model, distribution and fixed parameters, and returns the
    lower `confidence` quantile of the estimated `p_survival` quantile.
    """
    from .fit import fit_endurance_curve
    rng = np.random.default_rng(seed)
    d = fit.data
    cap = d._right.max() if d._right.size else np.inf
    logcap = np.r_[np.full(d._uncensored.size, cap), d._right]
    S = d.S
    mu = fit.model.shape(np.log10(S), fit.params,
                         **fit.model.get_covariates(d))
    q = []
    for _ in range(n_boot):
        y = mu + fit.dist.rvs(fit.loc, fit.scale, size=S.size,
                              random_state=rng)
        ro = y >= logcap
        sim = FatigueTestData(S, 10 ** np.where(ro, logcap, y), ro,
                              R=d.R)
        try:
            f = fit_endurance_curve(sim, fit.model, fit.dist,
                                    _quiet=True, **fit.fit_kwds)
        except (ValueError, RuntimeError):
            continue
        q.append(f.model.shape(x, f.params, **cov)
                 + f.dist.ppf(1. - p_survival, f.loc, f.scale))
    return np.quantile(np.array(q), 1. - confidence, axis=0)


# -- Confidence intervals for the standard deviation ------------------------
def exact_std_interval(fit, confidence):
    """Chi-square interval, normal distribution without run-outs."""
    alpha = 1. - confidence
    q = stats.chi2.ppf([1. - alpha / 2., alpha / 2.], fit.dof)
    lo, hi = fit.std * np.sqrt(fit.dof / q)
    return (float(lo), float(hi))


def lr_std_interval(fit, confidence):
    """Likelihood ratio interval, profiling over the curve parameters."""
    from .fit import fit_endurance_curve
    crit = stats.chi2.ppf(confidence, 1)
    kwds = dict(fit.fit_kwds)

    def g(logscale):
        kwds["fscale"] = np.exp(logscale)
        f = fit_endurance_curve(fit.data, fit.model, fit.dist,
                                _quiet=True, **kwds)
        return 2. * (fit.loglik - f.loglik) - crit

    x0 = np.log(fit.scale)
    bounds = []
    for direction in (-1., 1.):
        step = 0.1
        while g(x0 + direction * step) < 0.:
            step *= 2.
            if step > 20.:
                raise RuntimeError("Could not bracket the interval")
        a, b = sorted((x0, x0 + direction * step))
        bounds.append(np.exp(optimize.brentq(g, a, b, xtol=1e-6)))
    unit_std = fit.dist.std(0., 1.)
    return (float(bounds[0] * unit_std), float(bounds[1] * unit_std))
