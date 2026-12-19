"""Incomplete gamma and beta functions and their inverses against scipy.special."""

from typing import SupportsFloat, cast

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sp
from omai_oracle.fixture import Case
from omai_oracle.helpers import FloatArray, loguniform, reference, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}


# Logs of the smaller tail directly, of the larger one through log1p of the other, so neither rounds to log(1).
def log_gammainc(a: FloatArray, x: FloatArray) -> FloatArray:
    p, q = sp.gammainc(a, x), sp.gammaincc(a, x)
    with np.errstate(divide="ignore"):  # the unselected branch may take log(0)
        return np.where(p < 0.5, np.log(p), np.log1p(-q))


def log_gammaincc(a: FloatArray, x: FloatArray) -> FloatArray:
    p, q = sp.gammainc(a, x), sp.gammaincc(a, x)
    with np.errstate(divide="ignore"):  # the unselected branch may take log(0)
        return np.where(q < 0.5, np.log(q), np.log1p(-p))


# Large a and b with x within four standard deviations of the mean a / (a + b): the region of the uniform asymptotic
# expansion, where a continued fraction needs of order sqrt(min(a, b)) terms.
def large_shapes() -> tuple[FloatArray, FloatArray, FloatArray]:
    g = rng(6)
    a = loguniform(g, 40, 1e3, 1e15)
    b = a * loguniform(g, 40, 0.2, 5)
    mu = a / (a + b)
    sd = np.sqrt(mu * (1 - mu) / (a + b + 1))
    x = mu + g.uniform(-4, 4, 40) * sd
    return a, b, x


# The reference for large shapes is the beta density integrated in 40-digit arithmetic (mpmath's tanh-sinh quadrature
# over 60 pieces of the smaller tail, which holds all but e^-1800 of it), not scipy.special.betainc: scipy's own value
# is off by 1e-9 relative at a = 3e7 and by up to 3e-2 at a = 5e14 on this grid, where the quadrature and the
# expansion agree to 1e-15.
def betainc_quadrature(a: FloatArray, b: FloatArray, x: FloatArray) -> FloatArray:
    mp.mp.dps = 40

    def one(ai: float, bi: float, xi: float) -> float:
        big_a, big_b, big_x = mp.mpf(ai), mp.mpf(bi), mp.mpf(xi)
        log_beta = mp.loggamma(big_a) + mp.loggamma(big_b) - mp.loggamma(big_a + big_b)
        mu = big_a / (big_a + big_b)
        sd = mp.sqrt(mu * (1 - mu) / (big_a + big_b + 1))

        def density(t: SupportsFloat) -> SupportsFloat:
            return mp.exp((big_a - 1) * mp.log(t) + (big_b - 1) * mp.log(1 - mp.mpf(t)) - log_beta)

        def mass(points: list[SupportsFloat]) -> float:
            return float(cast(SupportsFloat, mp.quad(density, points)))

        if big_x <= mu:
            lo = max(mu - 60 * sd, mp.mpf(0))
            return mass([lo + k * (big_x - lo) / 60 for k in range(61)])
        hi = min(mu + 60 * sd, mp.mpf(1))
        return 1 - mass([big_x + k * (hi - big_x) / 60 for k in range(61)])

    return np.array([one(float(ai), float(bi), float(xi)) for ai, bi, xi in zip(a, b, x, strict=True)])


def cases() -> list[Case]:
    g = rng(5)
    a = loguniform(g, 30, 0.1, 100)
    x = a * loguniform(g, 30, 0.1, 5)
    p = np.concatenate([g.uniform(0.01, 0.99, 28), [1e-6, 0.999999]])
    ba, bb = loguniform(g, 30, 0.1, 100), loguniform(g, 30, 0.1, 100)
    bx = g.uniform(0.01, 0.99, 30)
    ints = np.array([1.0, 2, 3, 5, 1, 2])
    return [
        reference("gammainc", "gammainc", sp.gammainc, [a, x]),
        reference("gammaincc", "gammaincc", sp.gammaincc, [a, x]),
        reference("logGammainc", "logGammainc", log_gammainc, [a, x]),
        reference("logGammaincc", "logGammaincc", log_gammaincc, [a, x]),
        reference("gammaincinv", "gammaincinv", sp.gammaincinv, [a, p]),
        reference("gammainccinv", "gammainccinv", sp.gammainccinv, [a, p]),
        reference("betainc", "betainc", sp.betainc, [ba, bb, bx]),
        reference("betainc/integer-shapes", "betainc", sp.betainc, [ints, ints[::-1], bx[:6]]),
        reference("betainc/large-shapes", "betainc", betainc_quadrature, list(large_shapes())),
        reference("betaincinv", "betaincinv", sp.betaincinv, [ba, bb, p]),
    ]
