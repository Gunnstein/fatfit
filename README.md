<img src="https://raw.githubusercontent.com/gunnstein/fatfit/main/docs/logo/fatfit_logo.svg" width="260" alt="fatfit">

# fatfit

Statistical analysis of fatigue test data for determining endurance (S-N)
curves. `fatfit` is a companion to [fatpack](https://github.com/gunnstein/fatpack):
it derives mean and design curves from test data, and returns them as fatpack endurance curve objects.

## Features

`S` is always the stress range, as in fatpack, so fitted curves can be
used directly in fatpack's damage calculations; `data.Sa = S / 2` is the
amplitude. Data tabulated as amplitudes must be multiplied by two.

- Fatigue test data with run-outs (right-censored data), held in a subclass
  of `scipy.stats.CensoredData`.
- Maximum likelihood fit of a linear (Basquin) endurance curve
  `log10 N = log10 C - m log10 S` with free or fixed slope, for any
  location-scale distribution of `log10 N` in `scipy.stats`
  (`norm`: log-normal life, `gumbel_l`: Weibull life).
- Run-outs treated as censored (ASTM E3498), ignored (ASTM E739,
  ISO 12107) or as failures. Without run-outs and with the normal
  distribution, the fit equals ordinary least squares.
- Standard deviation of `log10 N` with exact (chi-square) or likelihood
  ratio confidence intervals.
- Coefficient of determination `fit.rsquared`: ordinary R² without
  run-outs, likelihood ratio (Cox-Snell) R² with run-outs, and AIC for
  comparing models.
- Design curves as lower confidence bounds on a survival quantile: exact
  tolerance limits (Owen, as IIW and ISO 12107), Wald bounds, and
  parametric bootstrap.
- Stress ratio R and mean stress Sm per specimen, with a warning when a
  data set mixes several mean stress levels and `split_by` to separate
  them.
- Walker mean stress model: fits the Walker exponent gamma together with
  the curve to data at several stress ratios (Dowling et al. 2009), with
  run-outs censored. The result is consistent with
  `fatpack.find_walker_equivalent_stress`.
- Plotting with matplotlib (optional): test data with run-out arrows,
  mean and design curves, and Walker equivalent stress plots, combined
  freely on one set of axes.
- Example datasets from ASTM E739, ASTM E3498 and Dowling (2013), used as
  regression tests.

## Installation

Install from PyPI:

```bash
pip install fatfit
```

To include matplotlib for the plotting module `fatfit.plotting`:

```bash
pip install "fatfit[plot]"
```

Requires Python ≥ 3.11, numpy, scipy ≥ 1.15 and fatpack; these are
installed automatically. The development version can be installed from
GitHub with `pip install git+https://github.com/gunnstein/fatfit.git`.

## Example

```python
import fatfit
from scipy import stats

data = fatfit.datasets.load_astm_e3498_stainless_steel()
fit = fatfit.fit_endurance_curve(data)       # run-outs censored

fit.params["m"], fit.loc, fit.std            # slope, log10 C, std of log10 N
fit.get_std_confidence_interval(0.95)
fit.rsquared                                 # 0.942, Cox-Snell R2 (run-outs)
mean_curve = fit.get_mean_curve()            # fatpack.LinearEnduranceCurve
design_curve = fit.get_design_curve(p_survival=0.95, confidence=0.75)

# Fixed slope and failures only, as for welded details in EN 1993-1-9
fit3 = fatfit.fit_endurance_curve(data.treat_runouts("ignore"),
                                  fatfit.LinearModel(m=3))

# Weibull life distribution
fitw = fatfit.fit_endurance_curve(data, dist=stats.gumbel_l)
```

## Mean stress

All specimens in a data set are assumed to be tested at the same mean
stress or stress ratio, as in ASTM E3498 (1.8, Note 4), ASTM E739 and
ISO 12107. Give `R` or `Sm` when creating the data and
`fit_endurance_curve` warns (`MixedMeanStressWarning`) if the data
contain more than one level:

```python
data = fatfit.FatigueTestData(S, N, runout, R=R)
data.Sm                                      # derived from R and S
```

If only one of `R` and `Sm` is given, the other is derived from it.
A data set counts as a single level if all specimens share either the
same R or the same Sm. To fit each stress ratio separately:

```python
fits = {R: fatfit.fit_endurance_curve(d)
        for R, d in data.split_by("R").items()}
```

Alternatively, transform the stress ranges to an equivalent zero mean
stress range with a mean stress correction from fatpack, and fit the
transformed data. The resulting curve is a zero mean stress curve, to be
used with the same correction in fatpack. The correction is then assumed
to be exact, so any error in it ends up as additional scatter:

```python
import fatpack

Seq = fatpack.find_walker_equivalent_stress(S, Sm, gamma=0.5)
fit = fatfit.fit_endurance_curve(fatfit.FatigueTestData(Seq, N, runout))
```

With data at two or more stress ratios, the Walker exponent gamma can be
estimated together with the curve, as in Dowling et al. (2009). The
fitted curve is for R = -1 and is used with the same gamma in fatpack:

```python
fit = fatfit.fit_endurance_curve(data, fatfit.WalkerModel())
gamma = fit.params["gamma"]
fit.get_quantile_log_endurance(S, R=0.1)     # median log10 N at R = 0.1

St = fatpack.find_walker_equivalent_stress(S, Sm, gamma)
damage = fit.get_design_curve().find_miner_sum(St)

# gamma fixed, e.g. estimated for a steel from the ultimate strength
gamma = fatfit.WalkerModel.estimate_gamma_steel(900.)
fit = fatfit.fit_endurance_curve(data, fatfit.WalkerModel(gamma=gamma))
```

For welded details, the S-N curves of EN 1993-1-9, IIW and DNV are given
in terms of the stress range only, because of the high residual stresses.

## Plotting

`fatfit.plotting` draws on matplotlib axes (`pip install "fatfit[plot]"`),
with N on the horizontal and the stress range on the vertical axis:

```python
import fatpack
import fatfit.plotting as fp

# Data, mean curve and design curve in one call
fp.plot_fit(fit, p_survival=0.95, confidence=0.75)

# Piece by piece: plot_curve takes any fatpack endurance curve
ax = fp.plot_data(data, label="Tests")      # run-outs: open, with arrow
fp.plot_curve(fit.get_mean_curve(), ax=ax, label="Mean")
fp.plot_curve(fatpack.TriLinearEnduranceCurve(71), ax=ax, ls=":",
              label="EC3 detail category 71")
fp.plot_data(other_data, ax=ax, label="Other series")
ax.legend()

fp.plot_data(data, by="R")                  # one colour per stress ratio
```

For a Walker fit, `plot_fit` draws the specimens at their equivalent
stress range at R = -1 together with the R = -1 curves.

## Releasing

Releases are published to PyPI by the GitHub Actions workflow
`.github/workflows/publish.yml` with trusted publishing.

One-time setup:

1. On pypi.org, under *Your account -> Publishing -> Add a new pending
   publisher*, enter project `fatfit`, owner `gunnstein`, repository
   `fatfit`, workflow `publish.yml` and environment `pypi`. Do the
   same on test.pypi.org with environment `testpypi`.
2. On GitHub, under *Settings -> Environments*, create the environments
   `pypi` and `testpypi` (optionally requiring approval).
3. Optionally, enable the repository on zenodo.org, under *GitHub* in the
   account menu, to have Zenodo archive each GitHub release.

To release, bump `fatfit.__version__`, commit and push a matching tag:

```bash
git tag v0.7.0
git push origin main v0.7.0
```

The workflow runs the tests (`.github/workflows/tests.yml`), checks that
the tag matches the version, builds the package and publishes it to PyPI.
It then creates a GitHub release for the tag with the built files attached,
which Zenodo archives if the repository is enabled there. Run the workflow
manually from the Actions tab to publish a trial build to TestPyPI instead;
this does not create a GitHub release.

## References

- ASTM E739-10(2015), Standard Practice for Statistical Analysis of Linear
  or Linearized Stress-Life (S-N) and Strain-Life (e-N) Fatigue Data
  (withdrawn 2024).
- ASTM E3498-26, Standard Guide for Maximum Likelihood Estimation of Fatigue
  Life and Fatigue Strength from Experimental Data.
- ISO 12107:2012, Metallic materials - Fatigue testing - Statistical planning
  and analysis of data.
- EN 1993-1-9:2025, Eurocode 3: Design of steel structures - Part 1-9:
  Fatigue.
- N. E. Dowling, C. A. Calhoun and A. Arcari (2009), Mean stress effects in
  stress-life fatigue and the Walker equation. Fatigue Fract Engng Mater
  Struct 32, 163-179.
- N. E. Dowling (2009), Mean stress effects in strain-life fatigue. Fatigue
  Fract Engng Mater Struct 32, 1004-1019.
