"""Fatigue test data with run-outs as censored data."""
import warnings

import numpy as np
from scipy import stats

__all__ = ["FatigueTestData", "MixedMeanStressWarning"]

# Specimen properties besides S that are carried along with the data.
_COVARIATES = ("R", "Sm")


class MixedMeanStressWarning(UserWarning):
    """The data set contains more than one stress ratio or mean stress."""


class FatigueTestData(stats.CensoredData):
    """Fatigue test results as censored log10-lives with stress ranges.

    The values held by the `scipy.stats.CensoredData` base class are
    log10 N. Failures are uncensored, and run-outs are right-censored. The
    stress range of each observation is kept in `S_uncensored` and
    `S_right`.

    S is always the stress range (as in fatpack), and `Sa = S / 2` is the
    stress amplitude. Data given as amplitudes must be multiplied by two.

    The stress ratio R and/or mean stress Sm of each specimen may be given.
    If one is given, the other is derived from it:

        Sm = Sa (1 + R) / (1 - R),     R = (Sm - Sa) / (Sm + Sa).

    If both are given they must agree. R and Sm are kept with the data so
    that `fit_endurance_curve` can warn when a data set mixes several mean
    stress levels, and they are used by models that account for mean
    stress (WalkerModel). ASTM E3498 (1.8, Note 4) and the other standards
    assume that all specimens in a data set are tested at the same mean
    stress or stress ratio. Use `split_by` to separate such data, or
    transform the stress ranges to an equivalent zero mean stress range
    first (e.g. with `fatpack.find_walker_equivalent_stress`).

    Arguments
    ---------
    S : 1darray
        Stress ranges (or the strain, load or displacement equivalent),
        i.e. twice the amplitude.
    N : 1darray
        Cycles to failure, or to run-out for specimens that did not fail.
    runout : 1darray of bool, optional
        True for run-outs (no failure at N cycles).
    R : float or 1darray, optional
        Stress ratio, R = S_min / S_max, of each specimen. A float applies
        to all specimens.
    Sm : float or 1darray, optional
        Mean stress of each specimen. A float applies to all specimens.

    Example
    -------
    >>> import fatfit
    >>> data = fatfit.FatigueTestData([200., 150., 100., 80.],
    ...                               [2.1e5, 6.3e5, 1.9e6, 1e7],
    ...                               runout=[False, False, False, True],
    ...                               R=0.1)
    >>> data
    FatigueTestData(4 values: 3 not censored, 1 right-censored)
    >>> data.R
    array([0.1, 0.1, 0.1, 0.1])
    >>> data.Sm.round(2)
    array([122.22,  91.67,  61.11,  48.89])
    """

    def __init__(self, S, N, runout=None, R=None, Sm=None):
        S = np.asarray(S, dtype=float).ravel()
        N = np.asarray(N, dtype=float).ravel()
        if runout is None:
            runout = np.zeros(S.shape, dtype=bool)
        runout = np.asarray(runout, dtype=bool).ravel()
        if not (S.shape == N.shape == runout.shape):
            raise ValueError("S, N and runout must have the same length")
        if np.any(S <= 0) or np.any(N <= 0):
            raise ValueError("S and N must be positive")
        y = np.log10(N)
        super().__init__(uncensored=y[~runout], right=y[runout])
        self.S_uncensored = S[~runout]
        self.S_right = S[runout]

        given = {}
        for name, value in (("R", R), ("Sm", Sm)):
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.ndim == 0:
                value = np.full(S.shape, float(value))
            value = value.ravel()
            if value.shape != S.shape:
                raise ValueError(
                    "{0} must be a float or have the same length as S"
                    .format(name))
            given[name] = value
        self._given = tuple(given)
        Sa = S / 2.
        if "R" in given:
            if np.any(given["R"] == 1.):
                raise ValueError("R = 1 is not possible for S > 0")
            Sm_from_R = mean_stress_from_stress_ratio(Sa, given["R"])
            if "Sm" in given:
                tol = 1e-6 * (np.abs(given["Sm"]) + Sa)
                if np.any(np.abs(Sm_from_R - given["Sm"]) > tol):
                    raise ValueError("R and Sm are inconsistent with the stress "
                                 "ranges S")
            else:
                given["Sm"] = Sm_from_R
        elif "Sm" in given:
            given["R"] = stress_ratio_from_mean_stress(Sa, given["Sm"])
        for name in _COVARIATES:
            value = given.get(name)
            unc, right = ((None, None) if value is None
                          else (value[~runout], value[runout]))
            setattr(self, name + "_uncensored", unc)
            setattr(self, name + "_right", right)

    def __str__(self):
        return super().__str__().replace("CensoredData", "FatigueTestData", 1)

    __repr__ = __str__

    def _covariate(self, name):
        unc = getattr(self, name + "_uncensored")
        if unc is None:
            return None
        return np.concatenate([unc, getattr(self, name + "_right")])

    @property
    def R(self):
        """Stress ratios, failures first, then run-outs.

        Derived from Sm if only Sm was given, None if neither was given.
        """
        return self._covariate("R")

    @property
    def Sm(self):
        """Mean stresses, failures first, then run-outs.

        Derived from R if only R was given, None if neither was given.
        """
        return self._covariate("Sm")

    @property
    def Sa(self):
        """Stress amplitudes Sa = S / 2, failures first, then run-outs."""
        return self.S / 2.

    def _subset(self, keep, runout):
        """New data with the specimens in `keep` (in the order of S)."""
        kw = {name: self._covariate(name)[keep] for name in self._given}
        return FatigueTestData(self.S[keep], self.N[keep], runout[keep],
                               **kw)

    def get_levels(self, name, decimals=3):
        """Return the distinct values of a specimen property.

        Arguments
        ---------
        name : {'R', 'Sm'}
        decimals : int
            Values are rounded to this many decimals before comparison, so
            that nominally equal values are treated as equal.

        Returns
        -------
        1darray or None
            Sorted distinct values, None if neither R nor Sm was given.
        """
        if name not in _COVARIATES:
            raise ValueError("name must be one of {0}".format(_COVARIATES))
        values = self._covariate(name)
        if values is None:
            return None
        return np.unique(np.round(values, decimals))

    def check_mean_stress(self, decimals=3, stacklevel=1):
        """Warn if the data contain more than one mean stress level.

        A test series is run either at constant stress ratio R (so that Sm
        varies with S) or at constant mean stress Sm (so that R varies with
        S). The data are taken to be at a single level if all specimens
        share either the same R or the same Sm.

        Arguments
        ---------
        decimals : int
            Values are rounded to this many decimals before comparison.
        stacklevel : int
            Passed on to `warnings.warn`, relative to the caller.

        Returns
        -------
        bool
            True if all specimens share the same R or the same Sm, or if
            neither was given.
        """
        if self.R is None:
            return True
        levels = {name: self.get_levels(name, decimals)
                  for name in _COVARIATES}
        if min(v.size for v in levels.values()) <= 1:
            return True
        R = levels["R"]
        warnings.warn(
            "The data contain {0} different stress ratios R ({1}) and {2} "
            "different mean stresses Sm. The fit assumes a single mean "
            "stress level (ASTM E3498 1.8). Fit each level separately, see "
            "FatigueTestData.split_by, use a model that accounts for mean "
            "stress (WalkerModel), or transform S to an equivalent stress "
            "range first."
            .format(R.size, ", ".join("{0:g}".format(v) for v in R[:6])
                    + (", ..." if R.size > 6 else ""), levels["Sm"].size),
            MixedMeanStressWarning, stacklevel=stacklevel + 1)
        return False

    def split_by(self, name, decimals=3):
        """Split the data by stress ratio or mean stress.

        Arguments
        ---------
        name : {'R', 'Sm'}
        decimals : int
            Values are rounded to this many decimals before grouping.

        Returns
        -------
        dict
            {level: FatigueTestData} for each distinct value of `name`.

        Example
        -------
        >>> import fatfit
        >>> data = fatfit.FatigueTestData([200., 150., 200., 150.],
        ...                               [1e5, 4e5, 3e5, 9e5],
        ...                               R=[0.5, 0.5, -1., -1.])
        >>> {R: len(d) for R, d in data.split_by("R").items()}
        {-1.0: 2, 0.5: 2}
        """
        levels = self.get_levels(name, decimals)
        if levels is None:
            raise ValueError("Neither R nor Sm was given for this data")
        values = np.round(self._covariate(name), decimals)
        runout = self.runout
        return {float(level): self._subset(values == level, runout)
                for level in levels}

    @property
    def S(self):
        """Stress ranges, failures first, then run-outs."""
        return np.concatenate([self.S_uncensored, self.S_right])

    @property
    def N(self):
        """Cycles, failures first, then run-outs."""
        return 10 ** np.concatenate([self._uncensored, self._right])

    @property
    def runout(self):
        """Run-out flags, failures first, then run-outs."""
        return np.r_[np.zeros(self._uncensored.size, bool),
                     np.ones(self._right.size, bool)]

    def treat_runouts(self, how="censored"):
        """Return a copy of the data with a given treatment of run-outs.

        Arguments
        ---------
        how : {'censored', 'ignore', 'failure'}
            'censored': keep run-outs as right-censored (default, ML).
            'ignore': drop run-outs, i.e. ASTM E739 / ISO 12107 analysis
                of failures only.
            'failure': treat run-outs as failures at the run-out
                cycles. Biased towards short lives (E739 Note 15).

        Without run-outs, `fit_endurance_curve` with `scipy.stats.norm`
        gives the ordinary least squares estimates of the curve.

        Returns
        -------
        FatigueTestData
        """
        runout = self.runout
        n = runout.size
        if how == "censored":
            keep = np.ones(n, bool)
        elif how == "ignore":
            keep, runout = ~runout, np.zeros(n, bool)
        elif how == "failure":
            keep, runout = np.ones(n, bool), np.zeros(n, bool)
        else:
            raise ValueError("how must be 'censored', 'ignore' or 'failure'")
        return self._subset(keep, runout)

    def detrend(self, g, covariates=None):
        """Return log10 N - g(log10 S, **cov) as a plain
        `scipy.stats.CensoredData`.

        Arguments
        ---------
        g : callable
            Curve shape, maps log10 S (and covariates) to log10 N, without
            the intercept.
        covariates : dict, optional
            Arrays in the order of `S` (failures first), passed to `g` as
            keyword arguments.
        """
        covariates = covariates or {}
        n = self._uncensored.size
        cov_unc = {k: v[:n] for k, v in covariates.items()}
        cov_right = {k: v[n:] for k, v in covariates.items()}
        return stats.CensoredData(
            uncensored=(self._uncensored
                        - g(np.log10(self.S_uncensored), **cov_unc)),
            right=self._right - g(np.log10(self.S_right), **cov_right))


def mean_stress_from_stress_ratio(Sa, R):
    """Mean stress from stress amplitude and stress ratio.

    Sm = Sa (1 + R) / (1 - R), and Sm = -Sa for R = +-inf (S_max = 0).
    """
    Sa, R = np.broadcast_arrays(np.asarray(Sa, float), np.asarray(R, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        Sm = Sa * (1. + R) / (1. - R)
    return np.where(np.isinf(R), -Sa, Sm)


def stress_ratio_from_mean_stress(Sa, Sm):
    """Stress ratio from stress amplitude and mean stress.

    R = (Sm - Sa) / (Sm + Sa), which is -inf for S_max = Sm + Sa = 0.
    """
    Sa, Sm = np.asarray(Sa, float), np.asarray(Sm, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (Sm - Sa) / (Sm + Sa)


def censored_loglik(dist, data, loc, scale):
    """Log-likelihood of right-censored `scipy.stats.CensoredData`.

    Failures contribute the log density and run-outs the log survival
    probability (ASTM E3498 Eq 5).
    """
    return (np.sum(dist.logpdf(data._uncensored, loc, scale))
            + np.sum(dist.logsf(data._right, loc, scale)))
