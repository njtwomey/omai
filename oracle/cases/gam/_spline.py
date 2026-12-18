"""Helpers for the references of the additive models: the natural cubic smoothing spline and penalised IRLS, in numpy.

A smooth with a knot at every distinct covariate value is the natural cubic smoothing spline, parameterised by its
values g at the knots. Its penalty is the matrix K of Green and Silverman, with g' K g the integrated squared second
derivative, and the family's penalised deviance D(g) + lambda g' K g is minimised by penalised iteratively reweighted
least squares, to convergence.
"""

import numpy as np
from omai_oracle.helpers import FloatArray


def roughness(x: FloatArray) -> FloatArray:
    """The Green and Silverman penalty matrix K of the natural cubic spline with knots x."""
    k = len(x)
    h = np.diff(x)
    m = k - 2
    b = np.zeros((m, m))
    d = np.zeros((m, k))
    for i in range(m):
        b[i, i] = (h[i] + h[i + 1]) / 3.0
        if i + 1 < m:
            b[i, i + 1] = h[i + 1] / 6.0
            b[i + 1, i] = h[i + 1] / 6.0
        d[i, i] = 1.0 / h[i]
        d[i, i + 2] = 1.0 / h[i + 1]
        d[i, i + 1] = -d[i, i] - d[i, i + 2]
    return np.asarray(d.T @ np.linalg.solve(b, d), dtype=np.float64)


def deviance(family: str, y: FloatArray, mu: FloatArray) -> float:
    if family == "poisson":
        return float(2.0 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)))
    if family == "binomial":
        part = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
        rest = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1.0) / (1 - mu)), 0.0)
        return float(2.0 * np.sum(part + rest))
    return float(2.0 * np.sum(-np.log(y / mu) + (y - mu) / mu))


def mean_of(family: str, eta: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-eta)) if family == "binomial" else np.exp(eta), dtype=np.float64)


def working(family: str, y: FloatArray, eta: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The IRLS weight and working response at a linear predictor."""
    mu = mean_of(family, eta)
    if family == "binomial":
        weight = mu * (1.0 - mu)
    elif family == "poisson":
        weight = mu
    else:
        weight = np.ones(len(y))
    return weight, eta + (y - mu) / (weight if family != "gamma" else mu)


def penalised_irls(
    family: str, y: FloatArray, k: FloatArray, lam: float
) -> tuple[FloatArray, FloatArray, float, float]:
    """Penalised IRLS with the canonical link (Poisson log, binomial logit) or the log link (gamma), to convergence.

    Each step is halved until it lowers the penalised deviance. Returns the linear predictor, the mean, the trace of the
    influence matrix and the deviance.
    """

    def penalised(eta: FloatArray) -> float:
        return deviance(family, y, mean_of(family, eta)) + lam * float(eta @ k @ eta)

    eta = np.log((y + 0.5) / (1.5 - y)) if family == "binomial" else np.log(y + 0.5)
    for _ in range(3000):
        weight, z = working(family, y, eta)
        step = np.linalg.solve(np.diag(weight) + lam * k, weight * z) - eta
        scale = 1.0
        # A step is rejected only if it raises the objective by more than rounding can explain.
        while penalised(eta + scale * step) > penalised(eta) + 1e-9 * (1.0 + abs(penalised(eta))) and scale > 1e-12:
            scale *= 0.5
        eta = eta + scale * step
        if float(np.max(np.abs(scale * step))) < 1e-10:
            break
    else:
        raise AssertionError("penalised IRLS did not converge")
    weight, _ = working(family, y, eta)
    mu = mean_of(family, eta)
    influence = np.linalg.solve(np.diag(weight) + lam * k, np.diag(weight))
    return eta, mu, float(np.trace(influence)), deviance(family, y, mu)
