"""Fatigue test data with run-outs as censored data."""
import numpy as np
from scipy import stats

__all__ = ["FatigueTestData"]


class FatigueTestData(stats.CensoredData):
    """Fatigue test results as censored log10-lives with stress ranges.

    The values held by the `scipy.stats.CensoredData` base class are
    log10 N. Failures are uncensored, and run-outs are right-censored. The
    stress range of each observation is kept in `S_uncensored` and
    `S_right`.

    Arguments
    ---------
    S : 1darray
        Stress ranges (or strain amplitudes, or any other amplitude).
    N : 1darray
        Cycles to failure, or to run-out for specimens that did not fail.
    runout : 1darray of bool, optional
        True for run-outs (no failure at N cycles).

    Example
    -------
    >>> import fatfit
    >>> data = fatfit.FatigueTestData([200., 150., 100., 80.],
    ...                               [2.1e5, 6.3e5, 1.9e6, 1e7],
    ...                               runout=[False, False, False, True])
    >>> data
    FatigueTestData(4 values: 3 not censored, 1 right-censored)
    """

    def __init__(self, S, N, runout=None):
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

    def __str__(self):
        return super().__str__().replace("CensoredData", "FatigueTestData", 1)

    __repr__ = __str__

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
        S, N, runout = self.S, self.N, self.runout
        if how == "censored":
            keep = np.ones(S.size, bool)
        elif how == "ignore":
            keep, runout = ~runout, np.zeros(S.size, bool)
        elif how == "failure":
            keep, runout = np.ones(S.size, bool), np.zeros(S.size, bool)
        else:
            raise ValueError("how must be 'censored', 'ignore' or 'failure'")
        return FatigueTestData(S[keep], N[keep], runout[keep])

    def detrend(self, g):
        """Return log10 N - g(log10 S) as a plain `scipy.stats.CensoredData`.

        Arguments
        ---------
        g : callable
            Curve shape, maps log10 S to log10 N (without the intercept).
        """
        return stats.CensoredData(
            uncensored=self._uncensored - g(np.log10(self.S_uncensored)),
            right=self._right - g(np.log10(self.S_right)))


def censored_loglik(dist, data, loc, scale):
    """Log-likelihood of right-censored `scipy.stats.CensoredData`.

    Failures contribute the log density and run-outs the log survival
    probability (ASTM E3498 Eq 5).
    """
    return (np.sum(dist.logpdf(data._uncensored, loc, scale))
            + np.sum(dist.logsf(data._right, loc, scale)))
