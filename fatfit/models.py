"""Endurance curve models."""
import numpy as np
from fatpack import LinearEnduranceCurve

__all__ = ["LinearModel"]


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

    def __init__(self, m=None):
        self.fixed = {} if m is None else {"m": float(m)}

    @staticmethod
    def shape(x, p):
        """Mean log10 N without the intercept at x = log10 S."""
        return -p["m"] * x

    def initial_guess(self, data):
        x = np.log10(data.S_uncensored)
        m = -np.polyfit(x, data._uncensored, 1)[0] if np.ptp(x) > 0 else 3.
        return {"m": m}

    def get_endurance_curve(self, loc, p, Nc=2e6):
        """Return the curve with intercept `loc` as a fatpack curve."""
        Sc = 10 ** ((loc - np.log10(Nc)) / p["m"])
        curve = LinearEnduranceCurve(Sc)
        curve.Nc, curve.m = Nc, p["m"]
        return curve
