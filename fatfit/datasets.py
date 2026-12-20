"""Example fatigue datasets from standards, used for verification.

Each loader returns a `FatigueTestData`. As everywhere in fatfit, S is the
range, i.e. twice the amplitude tabulated in the source (unitless plastic
strain amplitude for ASTM E739, strain amplitude in % for ASTM E3498,
stress amplitude in MPa for Dowling). Use `data.Sa` for the amplitudes as
given in the source.
"""
import numpy as np

from .data import FatigueTestData

__all__ = ["load_astm_e739_example1", "load_astm_e739_example2",
           "load_astm_e3498_nitinol", "load_astm_e3498_stainless_steel",
           "load_dowling_example_10_4"]


def load_astm_e739_example1():
    """ASTM E739 example 1 (8.3.1): low-cycle fatigue, 9 failures, no
    run-outs. S is the plastic strain range, twice the plastic strain
    amplitude of E739.

    Data from the 1976 E09.08 round robin (laboratory 43). The linear model
    is not rejected by the E739 lack-of-fit test (F = 3.62 < 5.79).
    Expected least squares estimates, in terms of the amplitude:
    log N = A + B log(Sa) with A = -0.24474, B = -1.45144, and s = 0.1058
    (E739 8.3.1.3). In terms of the range, log N = log C - m log S with
    m = -B and log C = A - B log 2 = 0.19219.
    """
    Sa = np.array([0.01636, 0.01609, 0.00675, 0.00682, 0.00179, 0.00160,
                   0.00165, 0.00053, 0.00054])
    N = [168, 200, 1000, 1180, 4730, 8035, 5254, 28617, 32650]
    return FatigueTestData(2. * Sa, N)


def load_astm_e739_example2():
    """ASTM E739 example 2 (8.3.2): low-cycle fatigue, 10 failures, no
    run-outs. S is the plastic strain range, twice the plastic strain
    amplitude of E739.

    Data from the 1976 E09.08 round robin (laboratory 34). The linear model
    is rejected by the E739 lack-of-fit test (F = 39.36 > 5.41).
    """
    Sa = np.array([0.0164, 0.0164, 0.0069, 0.0069, 0.00185, 0.00175,
                   0.00054, 0.00058, 0.000006, 0.000006])
    N = [153, 153, 563, 694, 3515, 3860, 17500, 20330, 60350, 121500]
    return FatigueTestData(2. * Sa, N)


def load_astm_e3498_nitinol():
    """ASTM E3498 Table X3.1: nitinol wire, rotary bend at 9000 RPM in
    phosphate buffered saline. S is the strain range in %, twice the strain
    amplitude of the table. 42 specimens,
    38 failures and 4 run-outs at 1e8 cycles.

    Rotary bending, so fully reversed loading, R = -1.

    From Weaver et al., Int. J. Fatigue 155 (2022), publicly available per
    US FDA SMG 2126.4.
    """
    Sa = np.repeat([2., 1.2, 1., 0.9, 0.8, 0.7, 0.6], 6)
    N = [1132, 1646, 1622, 1339, 1552, 1704,
         4938, 4740, 4487, 4983, 4790, 4799,
         8853, 9525, 8786, 8915, 7710, 9276,
         17057, 16259, 16103, 15658, 13025, 15880,
         36863, 23527, 26121, 18660, 21458, 22817,
         19999480, 17841401, 23177523, 65261, 29683979, 5080403,
         81705300, 89213509, 100000000, 100000000, 100000000, 100000000]
    runout = np.zeros(42, bool)
    runout[-4:] = True
    return FatigueTestData(2. * Sa, N, runout, R=-1.)


def load_astm_e3498_stainless_steel():
    """ASTM E3498 Table X3.2: stainless steel wire, rotary bend at 72 RPM in
    phosphate buffered saline. S is the strain range in %, twice the strain
    amplitude of the table. 30 specimens,
    24 failures and 6 run-outs at 1e6 cycles.

    Rotary bending, so fully reversed loading, R = -1.

    From Weaver et al., Int. J. Fatigue 155 (2022), publicly available per
    US FDA SMG 2126.4. E3498 Table 4 gives AIC = 519.06 for the
    Basquin-lognormal and 521.82 for the Basquin-Weibull fatigue-life
    model (likelihood in terms of the density of N).
    """
    Sa = np.repeat([0.96, 0.68, 0.49, 0.40, 0.30], 6)
    N = [1666, 2880, 2655, 3043, 3046, 2741,
         8241, 7082, 7701, 7171, 6681, 7254,
         32056, 37251, 38060, 32730, 25875, 31292,
         187282, 160123, 179450, 144293, 229087, 158227,
         1e6, 1e6, 1e6, 1e6, 1e6, 1e6]
    runout = np.zeros(30, bool)
    runout[-6:] = True
    return FatigueTestData(2. * Sa, N, runout, R=-1.)


def load_dowling_example_10_4():
    """Dowling (2013) Example 10.4: double-edge-notched plates of 2024-T3
    aluminium (kt = 2.15) under axial load at four mean stresses,
    Sm = 0, 69, 138 and 207 MPa. 28 failures, no run-outs.

    S is the nominal stress range 2 (Smax - Sm) in MPa, and the mean stress
    Sm of each test is given, so that R = (2 Sm - Smax) / Smax is derived.

    Dowling fits the Walker equation by multiple linear regression (Eqs
    10.33-10.37) and obtains m1 = -4.598, m2 = -3.369, c = 14.644, i.e.
    B = -0.2175, gamma = 0.7326 and A = 1531 MPa in Sar = A Nf**B, with the
    stress amplitude. In fatfit's WalkerModel, with the stress range, this
    is m = -1/B = 4.598 and log10 C = c + m log 2 = 16.028.

    Data from Grover et al. (1951), as tabulated in N. E. Dowling (2013),
    Mechanical Behavior of Materials, 4th ed., Pearson, Table E10.4(a).
    """
    Smax = np.array([241, 207, 172, 138, 103, 103,
                     303, 276, 241, 207, 207, 172, 152, 145,
                     362, 338, 338, 310, 276, 241, 214, 214,
                     414, 372, 345, 310, 293, 276], dtype=float)
    Sm = np.repeat([0., 69., 138., 207.], [6, 8, 8, 6])
    N = [3500, 6500, 17400, 70000, 754000, 210000,
         3000, 6500, 14900, 35000, 43400, 124200, 168700, 507400,
         3100, 9300, 6000, 21800, 48300, 82200, 128500, 218700,
         4500, 9600, 25700, 63500, 152900, 315500]
    return FatigueTestData(2. * (Smax - Sm), N, Sm=Sm)
