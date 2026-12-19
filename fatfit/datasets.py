"""Example fatigue datasets from standards, used for verification.

Each loader returns a `FatigueTestData`. The amplitude S is in the units of
the source (unitless plastic strain amplitude for ASTM E739, strain
amplitude in % for ASTM E3498).
"""
import numpy as np

from .data import FatigueTestData

__all__ = ["load_astm_e739_example1", "load_astm_e739_example2",
           "load_astm_e3498_nitinol", "load_astm_e3498_stainless_steel"]


def load_astm_e739_example1():
    """ASTM E739 example 1 (8.3.1): low-cycle fatigue, plastic strain
    amplitude, 9 failures, no run-outs.

    Data from the 1976 E09.08 round robin (laboratory 43). The linear model
    is not rejected by the E739 lack-of-fit test (F = 3.62 < 5.79).
    Expected least squares estimates: A = -0.24474, B = -1.45144,
    s = 0.1058 (E739 8.3.1.3).
    """
    S = [0.01636, 0.01609, 0.00675, 0.00682, 0.00179, 0.00160, 0.00165,
         0.00053, 0.00054]
    N = [168, 200, 1000, 1180, 4730, 8035, 5254, 28617, 32650]
    return FatigueTestData(S, N)


def load_astm_e739_example2():
    """ASTM E739 example 2 (8.3.2): low-cycle fatigue, plastic strain
    amplitude, 10 failures, no run-outs.

    Data from the 1976 E09.08 round robin (laboratory 34). The linear model
    is rejected by the E739 lack-of-fit test (F = 39.36 > 5.41).
    """
    S = [0.0164, 0.0164, 0.0069, 0.0069, 0.00185, 0.00175, 0.00054,
         0.00058, 0.000006, 0.000006]
    N = [153, 153, 563, 694, 3515, 3860, 17500, 20330, 60350, 121500]
    return FatigueTestData(S, N)


def load_astm_e3498_nitinol():
    """ASTM E3498 Table X3.1: nitinol wire, rotary bend at 9000 RPM in
    phosphate buffered saline, strain amplitude in %. 42 specimens,
    38 failures and 4 run-outs at 1e8 cycles.

    From Weaver et al., Int. J. Fatigue 155 (2022), publicly available per
    US FDA SMG 2126.4.
    """
    S = np.repeat([2., 1.2, 1., 0.9, 0.8, 0.7, 0.6], 6)
    N = [1132, 1646, 1622, 1339, 1552, 1704,
         4938, 4740, 4487, 4983, 4790, 4799,
         8853, 9525, 8786, 8915, 7710, 9276,
         17057, 16259, 16103, 15658, 13025, 15880,
         36863, 23527, 26121, 18660, 21458, 22817,
         19999480, 17841401, 23177523, 65261, 29683979, 5080403,
         81705300, 89213509, 100000000, 100000000, 100000000, 100000000]
    runout = np.zeros(42, bool)
    runout[-4:] = True
    return FatigueTestData(S, N, runout)


def load_astm_e3498_stainless_steel():
    """ASTM E3498 Table X3.2: stainless steel wire, rotary bend at 72 RPM in
    phosphate buffered saline, strain amplitude in %. 30 specimens,
    24 failures and 6 run-outs at 1e6 cycles.

    From Weaver et al., Int. J. Fatigue 155 (2022), publicly available per
    US FDA SMG 2126.4. E3498 Table 4 gives AIC = 519.06 for the
    Basquin-lognormal and 521.82 for the Basquin-Weibull fatigue-life
    model (likelihood in terms of the density of N).
    """
    S = np.repeat([0.96, 0.68, 0.49, 0.40, 0.30], 6)
    N = [1666, 2880, 2655, 3043, 3046, 2741,
         8241, 7082, 7701, 7171, 6681, 7254,
         32056, 37251, 38060, 32730, 25875, 31292,
         187282, 160123, 179450, 144293, 229087, 158227,
         1e6, 1e6, 1e6, 1e6, 1e6, 1e6]
    runout = np.zeros(30, bool)
    runout[-6:] = True
    return FatigueTestData(S, N, runout)
