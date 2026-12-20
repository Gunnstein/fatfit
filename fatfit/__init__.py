"""fatfit: statistical analysis of fatigue test data and endurance curves.

A companion to fatpack. Fits endurance (S-N) curves to fatigue test data
with run-outs by maximum likelihood and derives mean and design curves,
returned as fatpack endurance curve objects.
"""
from . import datasets, plotting
from .bounds import tolerance_factor
from .data import FatigueTestData, MixedMeanStressWarning
from .fit import EnduranceCurveFit, fit_endurance_curve
from .models import LinearModel, WalkerModel

__all__ = ["FatigueTestData", "LinearModel", "WalkerModel",
           "fit_endurance_curve",
           "EnduranceCurveFit", "MixedMeanStressWarning", "tolerance_factor",
           "datasets", "plotting"]

__version__ = "0.6.1"
