"""fatfit: statistical analysis of fatigue test data and endurance curves.

A companion to fatpack. Fits endurance (S-N) curves to fatigue test data
with run-outs by maximum likelihood and derives mean and design curves,
returned as fatpack endurance curve objects.
"""
from . import datasets
from .bounds import tolerance_factor
from .data import FatigueTestData
from .fit import EnduranceCurveFit, fit_endurance_curve
from .models import LinearModel

__all__ = ["FatigueTestData", "LinearModel", "fit_endurance_curve",
           "EnduranceCurveFit", "tolerance_factor", "datasets"]

__version__ = "0.1.0"
