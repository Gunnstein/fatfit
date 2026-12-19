======
fatfit
======

Statistical analysis of fatigue test data for determining endurance (S-N)
curves. ``fatfit`` is a companion to `fatpack
<https://github.com/gunnstein/fatpack>`_: it derives mean and design curves
from test data, and returns them as fatpack endurance curve objects.

Features
--------

* Fatigue test data with run-outs (right-censored data), held in a subclass
  of ``scipy.stats.CensoredData``.
* Maximum likelihood fit of a linear (Basquin) endurance curve
  ``log10 N = log10 C - m log10 S`` with free or fixed slope, for any
  location-scale distribution of ``log10 N`` in ``scipy.stats``
  (``norm``: log-normal life, ``gumbel_l``: Weibull life).
* Run-outs treated as censored (ASTM E3498), ignored (ASTM E739,
  ISO 12107) or as failures. Without run-outs and with the normal
  distribution, the fit equals ordinary least squares.
* Standard deviation of ``log10 N`` with exact (chi-square) or likelihood
  ratio confidence intervals.
* Design curves as lower confidence bounds on a survival quantile: exact
  tolerance limits (Owen, as IIW and ISO 12107), Wald bounds, and
  parametric bootstrap.
* Example datasets from ASTM E739 and ASTM E3498, used as regression tests.

Installation
------------

Requires Python >= 3.10, numpy, scipy >= 1.15 and fatpack.

::

    pip install git+https://github.com/gunnstein/fatfit.git

Example
-------

::

    import fatfit
    from scipy import stats

    data = fatfit.datasets.load_astm_e3498_stainless_steel()
    fit = fatfit.fit_endurance_curve(data)       # run-outs censored

    fit.params["m"], fit.loc, fit.std            # slope, log10 C, std of log10 N
    fit.get_std_confidence_interval(0.95)
    mean_curve = fit.get_mean_curve()            # fatpack.LinearEnduranceCurve
    design_curve = fit.get_design_curve(p_survival=0.95, confidence=0.75)

    # Fixed slope and failures only, as for welded details in EN 1993-1-9
    fit3 = fatfit.fit_endurance_curve(data.treat_runouts("ignore"),
                                      fatfit.LinearModel(m=3))

    # Weibull life distribution
    fitw = fatfit.fit_endurance_curve(data, dist=stats.gumbel_l)

References
----------

* ASTM E739-10(2015), Standard Practice for Statistical Analysis of Linear
  or Linearized Stress-Life (S-N) and Strain-Life (e-N) Fatigue Data
  (withdrawn 2024).
* ASTM E3498-26, Standard Guide for Maximum Likelihood Estimation of Fatigue
  Life and Fatigue Strength from Experimental Data.
* ISO 12107:2012, Metallic materials - Fatigue testing - Statistical planning
  and analysis of data.
* EN 1993-1-9:2025, Eurocode 3: Design of steel structures - Part 1-9:
  Fatigue.
