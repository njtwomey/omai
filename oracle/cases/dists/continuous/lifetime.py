"""Lifetime and amplitude laws (dists/continuous/lifetime.ts) against scipy.stats, and against mpmath at extreme shapes,
where the numeric entropies and the far tails are hardest."""

from collections.abc import Callable
from typing import SupportsFloat, cast

import mpmath as mp
import numpy as np
import scipy
from omai_oracle.distributions import distribution_cases, method_case
from omai_oracle.fixture import Case
from scipy import stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "mpmath": mp.__version__}

# Family, scipy distribution, shape settings. Each is tried with loc and scale (0, 1) and (1.5, 2.5).
FAMILIES: tuple[tuple[str, stats.rv_continuous, tuple[tuple[float, ...], ...]], ...] = (
    ("rayleigh", stats.rayleigh, ((),)),
    ("maxwell", stats.maxwell, ((),)),
    ("chi", stats.chi, ((1.5,), (5.0,))),
    ("nakagami", stats.nakagami, ((0.7,), (3.0,))),
    ("rice", stats.rice, ((0.5,), (3.0,))),
    ("generalisedGamma", stats.gengamma, ((2.0, 1.5), (3.0, -2.0), (0.8, 0.6))),
    ("gompertz", stats.gompertz, ((0.3,), (2.5,))),
    ("burr", stats.burr, ((3.5, 0.8), (6.0, 2.0))),
    ("burr12", stats.burr12, ((3.5, 0.8), (6.0, 2.0))),
    ("logLogistic", stats.fisk, ((3.0,), (5.5,))),
    ("lomax", stats.lomax, ((2.5,), (6.0,))),
    ("powerLaw", stats.powerlaw, ((0.6,), (3.0,))),
)


def cases() -> list[Case]:
    levels = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    q = np.array([0.001, 0.05, 0.3, 0.77, 0.95, 0.999])
    out: list[Case] = []
    for family, dist, settings in FAMILIES:
        for i, shapes in enumerate(settings):
            for j, (loc, scale) in enumerate([(0.0, 1.0), (1.5, 2.5)]):
                # Arrays of shape [1], so that the moments have the shape the library gives them.
                params = [np.array([v]) for v in (*shapes, loc, scale)]
                frozen = dist(*params)
                x = np.concatenate([[loc - 0.5], frozen.ppf(levels)])
                out += distribution_cases(
                    f"{family}/{i}{j}",
                    family,
                    params,
                    frozen,
                    x,
                    q,
                    # scipy takes several of these entropies by adaptive quadrature, and the survival side of some
                    # through 1 - cdf.
                    tolerances={"entropy": 1e-7, "logSf": 1e-9, "variance": 1e-8},
                )
    return out + edge_cases()


def to_float(value: object) -> float:
    """An mpmath number as a float."""
    return float(cast(SupportsFloat, value))


def entropy_of(log_density: Callable[[SupportsFloat], SupportsFloat], points: list[SupportsFloat]) -> float:
    """-integral f log f over the pieces between `points`."""

    def integrand(x: SupportsFloat) -> SupportsFloat:
        lf = log_density(x)
        return -mp.exp(lf) * lf

    return to_float(mp.quad(integrand, points))


def entropy_in_log(log_density: Callable[[SupportsFloat], SupportsFloat], points: list[SupportsFloat]) -> float:
    """-integral f log f of a law on the half-line, taken over u = log x between `points` (in u)."""

    def integrand(u: SupportsFloat) -> SupportsFloat:
        x = mp.exp(u)
        lf = log_density(x)
        return -mp.exp(lf) * lf * x

    return to_float(mp.quad(integrand, points))


def edge_cases() -> list[Case]:
    """mpmath at 40 digits: entropies at extreme shapes (a far Rice law, Burr laws with tails of index 0.15) and the
    inverse survival function of the Rice law at 1e-12."""
    mp.mp.dps = 40
    out: list[Case] = []
    unit = [np.array([0.0]), np.array([1.0])]
    b = mp.mpf(30)

    def rice(at: SupportsFloat) -> SupportsFloat:
        x = mp.mpf(at)
        # x exp(-(x - b)^2 / 2) I0(x b) e^(-x b), with the scaled Bessel function, so nothing overflows.
        return mp.log(x) - (x - b) ** 2 / 2 + mp.log(mp.besseli(0, x * b) * mp.exp(-x * b))

    value = np.array([entropy_of(rice, [mp.mpf(0), mp.mpf(20), mp.mpf(25), b, mp.mpf(35), mp.mpf(40), mp.mpf(60)])])
    out.append(method_case("edge/rice", "rice", "entropy", [np.array([30.0]), *unit], None, value, rtol=1e-8))

    def rice_density(t: SupportsFloat) -> SupportsFloat:
        return mp.exp(rice(t))

    level = mp.mpf("1e-12")

    def gap(at: SupportsFloat) -> SupportsFloat:
        x = mp.mpf(at)
        return mp.log(mp.quad(rice_density, [x, x + 5, x + 20, mp.inf])) - mp.log(level)

    root = mp.findroot(gap, mp.mpf(37))
    at = np.array([1e-12])
    out.append(
        method_case("edge/rice", "rice", "isf", [np.array([30.0]), *unit], at, np.array([to_float(root)]), rtol=1e-10)
    )
    c, d = mp.mpf("0.5"), mp.mpf("0.3")
    # Tails of index 0.15 at one end: the integral is taken in log x, over pieces out to e^-3000 and e^3000 (in x itself
    # the mass below 1e-20 alone is a thousandth, which the quadrature does not resolve).
    pieces = [
        -mp.inf,
        *(mp.mpf(u) for u in (-3000, -1000, -300, -100, -30, -10, 0, 10, 30, 100, 300, 1000, 3000)),
        mp.inf,
    ]

    def burr(x: SupportsFloat) -> SupportsFloat:
        return mp.log(c * d) - (c + 1) * mp.log(x) - (d + 1) * mp.log1p(x ** (-c))

    def burr12(x: SupportsFloat) -> SupportsFloat:
        return mp.log(c * d) + (c - 1) * mp.log(x) - (d + 1) * mp.log1p(x**c)

    shape = [np.array([0.5]), np.array([0.3]), *unit]
    value = np.array([entropy_in_log(burr, pieces)])
    out.append(method_case("edge/burr", "burr", "entropy", shape, None, value, rtol=1e-8))
    value = np.array([entropy_in_log(burr12, pieces)])
    out.append(method_case("edge/burr12", "burr12", "entropy", shape, None, value, rtol=1e-8))
    return out
