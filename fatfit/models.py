"""Endurance curve models.

A model describes the mean log10 N about which the life is distributed,

    log10 N = loc + shape(log10 S, params, **covariates) + E

where `loc` is the curve intercept estimated by `dist.fit`, and `params`
are the shape parameters of the model (e.g. the inverse slope m). Models
that account for mean stress take specimen properties as covariates.

Model interface
---------------
names : tuple of str
    Names of the shape parameters, in fixed order.
fixed : dict
    Shape parameters held fixed, name: value.
uses_mean_stress : bool
    True if the model accounts for mean stress, so that data with several
    mean stress levels are expected.
shape(x, p, **cov)
    Mean log10 N without the intercept.
get_covariates(data)
    Covariates of the specimens in `data`, in the order of `data.S`.
get_covariates_at(S, **kwds)
    Covariates for evaluating the curve at stress ranges S.
initial_guess(data)
    Starting values of the shape parameters.
design_matrix(x, p, **cov)
    For models that are linear in loc and the free shape parameters (after
    reparametrisation): columns of d(mean log10 N)/d(parameters). Used for
    the exact tolerance limit.
validate(p)
    Check the estimated parameters, e.g. warn about unusual values.
get_endurance_curve(loc, p, Nc)
    The curve with intercept `loc` as a fatpack curve.
"""
import warnings

import numpy as np
from fatpack import LinearEnduranceCurve

__all__ = ["LinearModel", "WalkerModel"]


def _lstsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


class LinearModel:
    """Linear endurance curve, log10 N = log10 C - m log10 S.

    The Basquin (inverse power) relationship. The intercept log10 C is the
    location parameter of the life distribution and is estimated by
    `dist.fit`, the inverse slope m is the shape parameter of the model.

    Arguments
    ---------
    m : float, optional
        Fixed inverse slope (e.g. m=3 for welded details). Estimated if None.

    Attributes
    ----------
    names : tuple of str
        Names of the shape parameters of the model, in fixed order.
    fixed : dict
        Shape parameters held fixed, name: value.
    """
    names = ("m",)
    uses_mean_stress = False

    def __init__(self, m=None):
        self.fixed = {} if m is None else {"m": float(m)}

    @staticmethod
    def shape(x, p, **cov):
        """Mean log10 N without the intercept at x = log10 S."""
        return -p["m"] * x

    def get_covariates(self, data):
        return {}

    def get_covariates_at(self, S, **kwds):
        return {}

    def initial_guess(self, data):
        x = np.log10(data.S_uncensored)
        m = -np.polyfit(x, data._uncensored, 1)[0] if np.ptp(x) > 0 else 3.
        return {"m": m}

    def design_matrix(self, x, p, **cov):
        cols = [np.ones_like(x)]
        if "m" not in self.fixed:
            cols.append(-x)
        return np.column_stack(cols)

    def validate(self, p):
        pass

    def get_endurance_curve(self, loc, p, Nc=2e6):
        """Return the curve with intercept `loc` as a fatpack curve."""
        Sc = 10 ** ((loc - np.log10(Nc)) / p["m"])
        curve = LinearEnduranceCurve(Sc)
        curve.Nc, curve.m = Nc, p["m"]
        return curve


class WalkerModel:
    """Linear endurance curve with the Walker mean stress correction.

    The stress range S at stress ratio R is transformed to the equivalent
    fully reversed (R = -1, zero mean stress) stress range (Walker 1970,
    Dowling 2009 Eq 13)

        S_eq = S (2 / (1 - R))**(1 - gamma) = (2 S_max)**(1 - gamma) S**gamma

    and the life follows a linear curve in S_eq,

        log10 N = log10 C - m log10 S - m (1 - gamma) u,
        u = log10(2 / (1 - R)).

    This is the multiple linear regression of Dowling et al. (2009) Eqs
    10-13 (Dowling 2009 Eqs 15-18), written in terms of the stress range:
    with m = -1/b it is identical. Here the fit is by maximum likelihood, so
    run-outs can be included as censored observations.

    gamma = 1 means no mean stress effect (LinearModel), gamma = 0.5 is the
    Smith-Watson-Topper correction. Dowling et al. report gamma from about
    0.8 for low strength steels down to about 0.4 for high strength steels,
    about 0.47 for high strength aluminium alloys (2014, 2024, 7075) and
    about 0.65 for low strength ones (6061-T6, Al Mg4.5Mn). Without data at
    several stress ratios, gamma can be fixed, for steels e.g. from the
    ultimate tensile strength with `WalkerModel.estimate_gamma_steel`.

    The stress ratio of each specimen is taken from `FatigueTestData.R`,
    which is derived from the mean stress if only Sm was given. The model
    is not defined for S_max <= 0 (R >= 1 or R = -inf).

    The intercept log10 C and the curves returned by `get_mean_curve` and
    `get_design_curve` refer to R = -1. They are consistent with
    `fatpack.find_walker_equivalent_stress`:

    >>> import fatpack                                   # doctest: +SKIP
    >>> St = fatpack.find_walker_equivalent_stress(S, Sm,  # doctest: +SKIP
    ...                                            fit.params["gamma"])
    >>> fit.get_design_curve().find_miner_sum(St)        # doctest: +SKIP

    Estimating gamma requires failures at two or more stress ratios. Note
    that ASTM E3498 (1.8) does not cover variable mean stress.

    Arguments
    ---------
    m : float, optional
        Fixed inverse slope. Estimated if None.
    gamma : float, optional
        Fixed Walker exponent. Estimated if None.

    References
    ----------
    K. Walker (1970), ASTM STP 462, pp. 1-14.
    N. E. Dowling, C. A. Calhoun and A. Arcari (2009). Mean stress effects
    in stress-life fatigue and the Walker equation. Fatigue Fract Engng
    Mater Struct 32, 163-179.
    N. E. Dowling (2009). Mean stress effects in strain-life fatigue.
    Fatigue Fract Engng Mater Struct 32, 1004-1019.
    """
    names = ("m", "gamma")
    uses_mean_stress = True

    def __init__(self, m=None, gamma=None):
        self.fixed = {k: float(v) for k, v in dict(m=m, gamma=gamma).items()
                      if v is not None}

    @staticmethod
    def estimate_gamma_steel(ultimate_strength):
        """Estimate gamma for steels from the ultimate tensile strength.

        Dowling et al. (2009) Eq 20, a linear fit (R^2 = 0.68) to 18 steels
        with ultimate tensile strengths of about 400-2300 MPa,

            gamma = -0.0002000 * su + 0.8818    (su in MPa).

        Arguments
        ---------
        ultimate_strength : float
            Ultimate tensile strength in MPa.

        Example
        -------
        >>> from fatfit import WalkerModel
        >>> print("{0:.3f}".format(WalkerModel.estimate_gamma_steel(1000.)))
        0.682
        >>> model = WalkerModel(gamma=WalkerModel.estimate_gamma_steel(1000.))
        """
        su = np.asarray(ultimate_strength, dtype=float)
        if np.any((su < 400.) | (su > 2300.)):
            warnings.warn("Ultimate strength outside 400-2300 MPa, the "
                          "range of the data behind Dowling et al. (2009) "
                          "Eq 20", stacklevel=2)
        return -0.0002000 * su + 0.8818

    @staticmethod
    def shape(x, p, u):
        """Mean log10 N without the intercept, u = log10(2 / (1 - R))."""
        return -p["m"] * x - p["m"] * (1. - p["gamma"]) * u

    @staticmethod
    def _u_from_R(R):
        R = np.asarray(R, dtype=float)
        if np.any(~np.isfinite(R)) or np.any(R >= 1.):
            raise ValueError("The Walker model requires S_max > 0, "
                             "i.e. finite R < 1")
        return np.log10(2. / (1. - R))

    def get_covariates(self, data):
        if data.R is None:
            raise ValueError("The Walker model requires the stress ratio R "
                             "or mean stress Sm of each specimen")
        return {"u": self._u_from_R(data.R)}

    def get_covariates_at(self, S, R=None):
        """Covariates at S. Default R = -1 (zero mean stress)."""
        S = np.asarray(S, dtype=float)
        u = 0. if R is None else self._u_from_R(R)
        return {"u": np.broadcast_to(u, S.shape).astype(float)}

    def initial_guess(self, data):
        x = np.log10(data.S_uncensored)
        u = self.get_covariates(data)["u"][:x.size]
        y = data._uncensored
        if "gamma" not in self.fixed and np.unique(np.round(u, 6)).size < 2:
            raise ValueError("Estimating gamma requires failures at two or "
                             "more stress ratios, or fix gamma")
        one = np.ones_like(x)
        if "m" in self.fixed and "gamma" in self.fixed:
            return dict(self.fixed)
        if "gamma" in self.fixed:
            g = self.fixed["gamma"]
            m = -_lstsq(np.column_stack([one, x + (1. - g) * u]), y)[1]
            return {"m": m, "gamma": g}
        if "m" in self.fixed:
            m = self.fixed["m"]
            c = _lstsq(np.column_stack([one, u]), y + m * x)[1]
            return {"m": m, "gamma": 1. + c / m}
        _, bm, bu = _lstsq(np.column_stack([one, x, u]), y)
        return {"m": -bm, "gamma": 1. - bu / bm}

    def design_matrix(self, x, p, u):
        # log10 N = loc - m x - m (1 - gamma) u is linear in (loc, m, b)
        # with b = m (1 - gamma), or in (loc, gamma) for fixed m, or in
        # (loc, m) for fixed gamma.
        cols = [np.ones_like(x)]
        m_free, g_free = "m" not in self.fixed, "gamma" not in self.fixed
        if m_free and g_free:
            cols += [-x, -u]
        elif m_free:
            cols.append(-(x + (1. - p["gamma"]) * u))
        elif g_free:
            cols.append(p["m"] * u)
        return np.column_stack(cols)

    def validate(self, p):
        if not 0. <= p["gamma"] <= 1.:
            warnings.warn("Estimated Walker gamma = {0:.3f} is outside 0-1; "
                          "typical values are 0.4-0.8 (Dowling 2009). Check "
                          "the data or fix gamma.".format(p["gamma"]),
                          stacklevel=3)

    def get_endurance_curve(self, loc, p, Nc=2e6):
        """Return the R = -1 curve with intercept `loc` as a fatpack curve."""
        return LinearModel.get_endurance_curve(self, loc, p, Nc)
