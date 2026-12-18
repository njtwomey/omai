"""Robust scatter against statsmodels (covariance/scatter.ts): Tyler's M-estimator and Maronna's M-estimators.

Tyler's estimator is `statsmodels.robust.covariance.cov_tyler` on the rows centred at the location (it assumes a zero
location), scaled to trace p or determinant 1 by its own `normalize`, or to the chi-squared median of the distances
with statsmodels' private `_rescale` (its `normalize="normal"` computes that rescaling and then drops it, so the
library's default scaling is built from the pieces). The spatial median, which statsmodels does not have, is the
minimiser of the sum of Euclidean distances found with scipy's BFGS on the analytic gradient.

Maronna's M-estimators have no statsmodels function, so the reference is the defining fixed point written out with
statsmodels' building blocks: squared Mahalanobis distances (`mahalanobis`), the multivariate t weight (`weights_mvt`)
and the weighted mean and second moment (`cov_weighted`, divided by n as the maximum-likelihood estimate is) iterated
to a tolerance of 1e-14. The fixed point is unique for the t and Huber weights, so the iteration order does not
matter. The estimators fix the location (a point, the mean, the coordinate-wise or spatial median) or re-estimate it
as the weighted mean at every step (`joint`)."""

from collections.abc import Callable
from importlib import import_module
from importlib.metadata import version
from typing import cast

import numpy as np
import numpy.typing as npt
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.optimize import minimize
from statsmodels.robust.covariance import cov_tyler, cov_weighted, mahalanobis, weights_mvt

REFERENCE: dict[str, str] = {
    "statsmodels": version("statsmodels"),
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}

# Fixed points converged to 1e-14 here and to a relative change of 1e-12 in the library: the iterative tier.
TOL = {"rtol": 1e-7, "atol": 1e-9}

type Matrix = npt.NDArray[np.float64]

# `_rescale` is private to statsmodels (the public `cov_tyler(normalize="normal")` computes it and drops it), so it is
# looked up by name and given the type of what it takes and returns.
rescale: Callable[[Matrix, Matrix, Matrix], Matrix] = import_module("statsmodels.robust.covariance")._rescale


def heavy_rows(seed: int, n: int) -> Matrix:
    """Correlated heavy-tailed rows: a multivariate t with three degrees of freedom plus three far points."""
    g = rng(seed)
    a = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [-0.3, 0.4, 0.7]])
    z = g.standard_normal((n, 3)) @ a.T
    t = z / np.sqrt(g.chisquare(3, size=(n, 1)) / 3)
    t[:3] += np.array([12.0, -9.0, 8.0])
    return np.asarray(t + np.array([0.5, -0.2, 0.3]), dtype=np.float64)


def spatial_median(x: Matrix) -> Matrix:
    """The point that minimises the sum of Euclidean distances to the rows."""

    def objective(m: Matrix) -> float:
        return float(np.linalg.norm(x - m, axis=1).sum())

    def gradient(m: Matrix) -> Matrix:
        diff = m - x
        return np.asarray((diff / np.linalg.norm(diff, axis=1, keepdims=True)).sum(axis=0), dtype=np.float64)

    res = minimize(objective, x.mean(axis=0), jac=gradient, method="BFGS", options={"gtol": 1e-13, "maxiter": 1000})
    return np.asarray(res.x, dtype=np.float64)


def location_of(rule: str, x: Matrix) -> Matrix:
    if rule == "zero":
        return np.zeros(x.shape[1])
    if rule == "mean":
        return np.asarray(x.mean(axis=0))
    if rule == "median":
        return np.asarray(np.median(x, axis=0))
    return spatial_median(x)


def tyler_scatter(centred: Matrix, normalize: str) -> Matrix:
    """statsmodels' Tyler scatter; its signature types `normalize` as a bool, but it takes the strings."""
    return np.asarray(cov_tyler(centred, normalize=cast(bool, normalize), maxiter=5000, eps=1e-14).cov)


def tyler(x: Matrix, rule: str, normalise: str) -> tuple[Matrix, Matrix]:
    loc = location_of(rule, x)
    centred = x - loc
    if normalise == "trace":
        cov = tyler_scatter(centred, "trace")
    elif normalise == "determinant":
        cov = tyler_scatter(centred, "det")
    else:
        cov = rescale(centred, np.zeros(x.shape[1]), tyler_scatter(centred, "trace"))
    return loc, np.asarray(cov)


def fixed_point(x: Matrix, weight: Callable[[Matrix], Matrix], rule: str) -> tuple[Matrix, Matrix]:
    """Maronna's fixed point V = mean(u(d2) (x - mu)(x - mu)'), the location fixed by `rule` or the weighted mean."""
    n = x.shape[0]
    joint = rule == "joint"
    mu = x.mean(axis=0) if joint else location_of(rule, x)
    v = np.cov(x.T, bias=True) if joint else (x - mu).T @ (x - mu) / n
    for _ in range(20000):
        w = weight(mahalanobis(x - mu, cov=v))
        if joint:
            mu = np.asarray(w @ x / w.sum())
        nxt, _ = cov_weighted(x, w, center=mu, weights_cov_denom=n, ddof=0)
        done = np.max(np.abs(nxt - v)) < 1e-14 * np.max(np.abs(nxt))
        v = nxt
        if done:
            break
    return mu, np.asarray(v)


def outputs(x: Matrix, held: Matrix, loc: Matrix, cov: Matrix) -> dict[str, Matrix]:
    return {
        "location": loc,
        "covariance": cov,
        "precision": np.linalg.inv(cov),
        "mahalanobis": np.asarray(mahalanobis(held - loc, cov=cov)),
    }


def cases() -> list[Case]:
    x = heavy_rows(11, 90)
    held = heavy_rows(12, 20)[3:]
    out: list[Case] = []
    for rule, normalise in [
        ("zero", "trace"),
        ("zero", "determinant"),
        ("mean", "trace"),
        ("median", "chi2-median"),
        ("spatial-median", "chi2-median"),
        ("spatial-median", "trace"),
    ]:
        loc, cov = tyler(x, rule, normalise)
        out.append(
            case(
                f"tyler/{rule}/{normalise}",
                "tyler",
                [x, held],
                outputs(x, held, loc, cov),
                **TOL,
                location=rule,
                normalise=normalise,
            )
        )
    p = x.shape[1]
    for nu in [3.0, 8.0]:
        mu, v = fixed_point(x, lambda d2, nu=nu: weights_mvt(d2, nu, p), "joint")
        out.append(
            case(
                f"t/nu{nu}/joint",
                "mEstimator",
                [x, held],
                outputs(x, held, mu, v),
                **TOL,
                weight="t",
                nu=nu,
                location="joint",
            )
        )
    for rule in ["joint", "mean", "spatial-median"]:
        c = 2.0
        mu, v = fixed_point(x, lambda d2, c=c: np.minimum(1.0, c * c / d2), rule)
        out.append(
            case(
                f"huber/c{c}/{rule}",
                "mEstimator",
                [x, held],
                outputs(x, held, mu, v),
                **TOL,
                weight="huber",
                c=c,
                location=rule,
            )
        )
    mu, v = fixed_point(x, lambda d2: weights_mvt(d2, 5.0, p), "zero")
    out.append(
        case(
            "t/nu5.0/zero", "mEstimator", [x, held], outputs(x, held, mu, v), **TOL, weight="t", nu=5.0, location="zero"
        )
    )
    return out
