"""Acquisitions of Bayesian optimisation beyond the closed forms of `bayesian.py`, against scipy and pymoo:
- max-value entropy search for a minimised objective at given samples of the minimum, as the closed form of Wang and
  Jegelka (2017) with scipy's normal distribution;
- the quartiles of the minimum of independent Gaussians (P(min > z) = prod Phi((mu - z) / sigma)) by scipy's brentq, and
  the Gumbel for minima matched to them (the samples of max-value entropy search);
- multi-point expected improvement E[max(best - min_j Y_j, 0)] at given standard normal draws (numpy, exact), and for
  q = 2 by scipy's numerical integration over the bivariate normal (the Monte Carlo estimate must cover it);
- the expected improvement of a log-normal prediction by scipy's quad;
- the two-objective expected hypervolume improvement by numerical integration (scipy's quad, nested, with the kinks as
  break points) of the hypervolume improvement computed by pymoo's exact hypervolume."""

import math

import numpy as np
import numpy.typing as npt
import pymoo
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from pymoo.indicators.hv import HV
from scipy import integrate, optimize
from scipy.stats import norm

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "pymoo": pymoo.__version__, "numpy": np.__version__}

Array = npt.NDArray[np.float64]


def mes(mean: Array, std: Array, minima: Array) -> Array:
    gamma = (mean[:, None] - minima[None, :]) / std[:, None]
    return np.mean(gamma * norm.pdf(gamma) / (2 * norm.cdf(gamma)) - norm.logcdf(gamma), axis=1)


def mes_cases() -> list[Case]:
    g = rng(11)
    mean = g.normal(0, 1, size=9)
    std = g.uniform(0.2, 1.5, size=9)
    minima = np.sort(g.normal(-2.0, 0.4, size=6))
    return [case("mes/values", "mes", [mean, std, minima], mes(mean, std, minima), rtol=1e-10, atol=1e-12)]


def gumbel_case(name: str, seed: int, n: int) -> Case:
    g = rng(seed)
    mean = g.normal(0, 1, size=n)
    std = g.uniform(0.1, 1.0, size=n)

    def log_above(z: float) -> float:
        return float(np.sum(norm.logcdf((mean - z) / std)))

    lo = float(np.min(mean - 8 * std)) - 1.0
    hi = float(np.min(mean + 3 * std))

    def quantile(r: float) -> float:
        def gap(z: float) -> float:
            return log_above(z) - math.log(1 - r)

        return float(optimize.brentq(gap, lo, hi, xtol=1e-14, rtol=1e-14))

    quartiles = [quantile(r) for r in (0.25, 0.5, 0.75)]
    scale = (quartiles[2] - quartiles[0]) / (math.log(math.log(4)) - math.log(math.log(4 / 3)))
    location = quartiles[1] - scale * math.log(math.log(2))
    out = {"quartiles": quartiles, "location": location, "scale": scale}
    return case(name, "gumbel", [mean, std], out, rtol=1e-9, atol=1e-10)


def q_ei_draws() -> Case:
    g = rng(12)
    q = 3
    a = g.normal(0, 1, size=(q, q))
    cov = a @ a.T / q + 0.1 * np.eye(q)
    mean = g.normal(0, 1, size=q)
    best = -0.2
    z = g.standard_normal(size=(64, q))
    y = mean[None, :] + z @ np.linalg.cholesky(cov).T
    imp = np.maximum(best - y.min(axis=1), 0.0)
    out = {"value": float(imp.mean()), "se": float(imp.std(ddof=1) / math.sqrt(len(imp)))}
    return case("qei/draws", "qeiDraws", [mean, cov, z], out, rtol=1e-10, atol=1e-12, best=best)


def q_ei_exact() -> Case:
    mean = np.array([0.1, -0.2])
    cov = np.array([[0.5, 0.2], [0.2, 0.8]])
    best = 0.0
    chol = np.linalg.cholesky(cov)

    def integrand(z2: float, z1: float) -> float:
        y = mean + chol @ np.array([z1, z2])
        return max(best - float(y.min()), 0.0) * float(norm.pdf(z1) * norm.pdf(z2))

    value, _ = integrate.dblquad(integrand, -9, 9, -9, 9, epsabs=1e-11, epsrel=1e-10)
    return case("qei/exact-q2", "qeiExact", [mean, cov], float(value), rtol=1e-7, atol=1e-9, best=best)


def ehvi_point(front: Array, reference: Array, m: Array, s: Array) -> float:
    """E[HV(front + Y) - HV(front)] for Y ~ N(m, diag(s^2)), by nested quadrature with the kinks as break points."""
    hv = HV(ref_point=reference)
    base = float(hv(front))  # pyright: ignore[reportArgumentType]
    m1, m2 = float(m[0]), float(m[1])
    s1, s2 = float(s[0]), float(s[1])
    breaks1 = [float(v) for v in front[:, 0] if m1 - 10 * s1 < v < reference[0]]
    breaks2 = [float(v) for v in front[:, 1] if m2 - 10 * s2 < v < reference[1]]

    def improvement(y1: float, y2: float) -> float:
        return float(hv(np.vstack([front, [[y1, y2]]]))) - base  # pyright: ignore[reportArgumentType]

    def inner(y1: float) -> float:
        def along(y2: float) -> float:
            return improvement(y1, y2) * float(norm.pdf(y2, m2, s2))

        v, _ = integrate.quad(
            along, m2 - 10 * s2, float(reference[1]), points=breaks2 or None, limit=200, epsabs=1e-12, epsrel=1e-11
        )
        return v * float(norm.pdf(y1, m1, s1))

    v, _ = integrate.quad(
        inner, m1 - 10 * s1, float(reference[0]), points=breaks1 or None, limit=200, epsabs=1e-11, epsrel=1e-10
    )
    return float(v)


def ehvi_case(name: str, seed: int, k: int) -> Case:
    g = rng(seed)
    t = np.sort(g.uniform(0, 1, size=k))
    front = np.stack([t, 1 - np.sqrt(t)], axis=1) * 2.0
    reference = np.array([2.5, 2.5])
    means = np.array([[0.6, 0.6], [1.2, 0.3], [2.0, 2.0], [-0.5, 1.0]])
    stds = np.array([[0.3, 0.4], [0.2, 0.25], [0.5, 0.5], [0.6, 0.3]])
    out = [ehvi_point(front, reference, m, s) for m, s in zip(means, stds, strict=True)]
    return case(name, "ehvi", [means, stds, front, reference], np.asarray(out), rtol=1e-7, atol=1e-9)


def log_normal_ei() -> Case:
    """E[max(best - exp(Z), 0)] for a normal Z, by quadrature over z (the integrand is zero above log(best))."""
    mean = np.array([0.0, -1.0, 0.5, 2.0, 0.0, -3.0])
    std = np.array([1.0, 0.3, 2.0, 0.5, 0.05, 1.5])
    best = 1.7

    def one(m: float, s: float) -> float:
        def integrand(z: float) -> float:
            return (best - math.exp(z)) * float(norm.pdf(z, m, s))

        top = math.log(best)
        low = min(m - 12 * s, top - 1.0)
        v, _ = integrate.quad(integrand, low, top, points=[m] if low < m < top else None, epsabs=1e-13, epsrel=1e-13)
        return float(v)

    out = np.asarray([one(float(m), float(s)) for m, s in zip(mean, std, strict=True)])
    return case("logNormalEi/values", "logNormalEi", [mean, std], out, rtol=1e-9, atol=1e-11, best=best)


def cases() -> list[Case]:
    return [
        log_normal_ei(),
        *mes_cases(),
        gumbel_case("gumbel/small", 13, 5),
        gumbel_case("gumbel/grid", 14, 60),
        q_ei_draws(),
        q_ei_exact(),
        ehvi_case("ehvi/front3", 15, 3),
        ehvi_case("ehvi/front6", 16, 6),
    ]
