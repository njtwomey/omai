"""The posterior sampler of an additive model against the exact posterior of its coefficients.

The coefficient posterior at fixed smoothing parameters is proportional to exp(l(b) - b' S b / 2) for a family with
known scale. For the Gaussian family it is the normal distribution with mean (X'X + S)^-1 X'y and covariance
scale (X'X + S)^-1, written out here from a statsmodels B-spline design and penalty. For the Poisson and binomial
families with two coefficients it has no closed form, so its mean, standard deviations and correlation come from
numerical integration of the density over a fine grid (trapezoid rule, checked by halving the grid), which also shows
the skew that a normal approximation misses. A chain is compared on those moments within its Monte Carlo error: the
tolerances are several standard errors of the draws counted, so a chain that is biased or too narrow fails.
"""

import numpy as np
import pandas as pd
import scipy
import statsmodels
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.special import expit, gammaln
from statsmodels.gam.api import BSplines

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__, "scipy": scipy.__version__}


def log_density(family: str, design: FloatArray, y: FloatArray, penalty: FloatArray, beta: FloatArray) -> float:
    """The log posterior, up to a constant: log-likelihood minus half the penalty, at known scale 1."""
    eta = design @ beta
    if family == "poisson":
        loglik = float(np.sum(y * eta - np.exp(eta) - gammaln(y + 1.0)))
    else:
        loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    k = penalty.shape[0]
    tail = beta[len(beta) - k :]
    return loglik - 0.5 * float(tail @ penalty @ tail)


def grid_moments(
    family: str, design: FloatArray, y: FloatArray, penalty: FloatArray, points: int
) -> tuple[FloatArray, FloatArray, float]:
    """The mean, standard deviations and correlation of a two-coefficient posterior, by the trapezoid rule on a grid."""
    # The mode by Newton's method gives the centre and the scale of the grid.
    beta = np.zeros(2)
    k = penalty.shape[0]
    pen = np.zeros((2, 2))
    pen[2 - k :, 2 - k :] = penalty
    for _ in range(50):
        eta = design @ beta
        mu = np.exp(eta) if family == "poisson" else expit(eta)
        weight = mu if family == "poisson" else mu * (1.0 - mu)
        gradient = design.T @ (y - mu) - pen @ beta
        hessian = design.T @ (weight[:, None] * design) + pen
        beta = beta + np.linalg.solve(hessian, gradient)
    eta = design @ beta
    mu = np.exp(eta) if family == "poisson" else expit(eta)
    weight = mu if family == "poisson" else mu * (1.0 - mu)
    sd = np.sqrt(np.diag(np.linalg.inv(design.T @ (weight[:, None] * design) + pen)))
    axes = [beta[j] + sd[j] * np.linspace(-12.0, 12.0, points) for j in range(2)]
    first, second = np.meshgrid(axes[0], axes[1], indexing="ij")
    values = np.empty_like(first)
    for i in range(points):
        for j in range(points):
            values[i, j] = log_density(family, design, y, penalty, np.asarray([first[i, j], second[i, j]]))
    density = np.exp(values - values.max())
    weights = density / density.sum()
    mean = np.asarray([float(np.sum(weights * first)), float(np.sum(weights * second))])
    var = np.asarray(
        [float(np.sum(weights * (first - mean[0]) ** 2)), float(np.sum(weights * (second - mean[1]) ** 2))]
    )
    cov = float(np.sum(weights * (first - mean[0]) * (second - mean[1])))
    return mean, np.sqrt(var), cov / float(np.sqrt(var[0] * var[1]))


def cases() -> list[Case]:
    g = rng(909)
    out: list[Case] = []

    # Gaussian: a B-spline smooth at fixed smoothing parameter, scale known.
    n = 50
    x = np.sort(g.uniform(0.0, 1.0, n))
    smoother = BSplines(pd.DataFrame({"x": x}), df=[6], degree=[3])
    design = np.column_stack([np.ones(n), np.asarray(smoother.basis, dtype=np.float64)])
    lam = 2.0 * 1e-3
    penalty = lam * np.asarray(smoother.penalty_matrices[0], dtype=np.float64)
    scale = 0.09
    y = np.sin(6.0 * x) + 0.3 * g.normal(size=n)
    k = penalty.shape[0]
    full = np.zeros((design.shape[1], design.shape[1]))
    full[design.shape[1] - k :, design.shape[1] - k :] = penalty
    precision = design.T @ design + full
    mean = np.linalg.solve(precision, design.T @ y)
    sd = np.sqrt(scale * np.diag(np.linalg.inv(precision)))
    for method, draws, mean_tol, sd_tol in [("hmc", 4000, 0.12, 0.08), ("metropolis", 30000, 0.2, 0.12)]:
        out.append(
            case(
                f"gaussian/{method}/mean",
                "posterior",
                [design, penalty, y],
                {"mean": mean},
                rtol=0.0,
                atol=mean_tol * float(sd.max()),
                family="gaussian",
                scale=scale,
                method=method,
                draws=draws,
            )
        )
        out.append(
            case(
                f"gaussian/{method}/sd",
                "posterior",
                [design, penalty, y],
                {"sd": sd},
                rtol=sd_tol,
                atol=0.0,
                family="gaussian",
                scale=scale,
                method=method,
                draws=draws,
            )
        )

    # Poisson and binomial with an intercept and a slope, the slope ridge-penalised: grid moments.
    small = np.linspace(-1.0, 1.0, 12)
    counts = g.poisson(np.exp(0.2 + 0.8 * small)).astype(np.float64)
    wide = np.linspace(-1.0, 1.0, 16)
    flips = (g.uniform(size=16) < expit(0.2 + 1.8 * wide)).astype(np.float64)
    for family, covariate, response, ridge in [("poisson", small, counts, 1.0), ("binomial", wide, flips, 0.5)]:
        design2 = np.column_stack([np.ones(len(covariate)), covariate])
        penalty2 = np.asarray([[ridge]])
        coarse = grid_moments(family, design2, response, penalty2, 301)
        fine = grid_moments(family, design2, response, penalty2, 601)
        assert np.allclose(coarse[0], fine[0], rtol=1e-4, atol=1e-6)
        assert np.allclose(coarse[1], fine[1], rtol=1e-4)
        mean2, sd2, corr = fine
        for method, draws, mean_tol, sd_tol in [("hmc", 4000, 0.12, 0.08), ("metropolis", 30000, 0.2, 0.12)]:
            out.append(
                case(
                    f"{family}/{method}/mean",
                    "posterior",
                    [design2, penalty2, response],
                    {"mean": mean2},
                    rtol=0.0,
                    atol=mean_tol * float(sd2.max()),
                    family=family,
                    scale=1.0,
                    method=method,
                    draws=draws,
                )
            )
            out.append(
                case(
                    f"{family}/{method}/sd",
                    "posterior",
                    [design2, penalty2, response],
                    {"sd": sd2},
                    rtol=sd_tol,
                    atol=0.0,
                    family=family,
                    scale=1.0,
                    method=method,
                    draws=draws,
                )
            )
            out.append(
                case(
                    f"{family}/{method}/corr",
                    "posterior",
                    [design2, penalty2, response],
                    {"corr": np.asarray([corr])},
                    rtol=0.0,
                    atol=0.1 if method == "hmc" else 0.15,
                    family=family,
                    scale=1.0,
                    method=method,
                    draws=draws,
                )
            )
    return out
