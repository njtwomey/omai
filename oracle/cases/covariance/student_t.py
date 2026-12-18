"""The EM fit of the multivariate Student t (covariance/student-t.ts) against a direct maximisation of scipy's
log likelihood."""

from typing import Any

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy import optimize, stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}

# scipy-stubs types the degrees of freedom as an integer; scipy takes any positive number.
stats_any: Any = stats


def fit_t(x: FloatArray, df: float | None) -> tuple[FloatArray, FloatArray, float, float]:
    """The maximum likelihood multivariate t by BFGS on the location, the Cholesky factor (log diagonal) and log df."""
    n, p = x.shape
    lower = np.tril_indices(p)

    def unpack(theta: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        loc = theta[:p]
        factor = np.zeros((p, p))
        factor[lower] = theta[p : p + lower[0].size]
        np.fill_diagonal(factor, np.exp(np.diag(factor)))
        nu = float(np.exp(theta[-1])) if df is None else df
        return loc, factor @ factor.T, nu

    def objective(theta: FloatArray) -> float:
        loc, shape, nu = unpack(theta)
        return -float(np.sum(stats_any.multivariate_t.logpdf(x, loc, shape, nu))) / n

    start = np.zeros(p + lower[0].size + (1 if df is None else 0))
    start[:p] = x.mean(axis=0)
    if df is None:
        start[-1] = np.log(5.0)
    best = optimize.minimize(objective, start, method="BFGS", options={"gtol": 1e-9, "maxiter": 2000})
    loc, shape, nu = unpack(best.x)
    return loc, shape, nu, -float(best.fun) * n


def fit_cases() -> list[Case]:
    g = rng(53)
    truth = np.array([[2.0, 0.8], [0.8, 1.0]])
    heavy = np.asarray(stats_any.multivariate_t.rvs(np.array([1.0, -1.0]), truth, df=3, size=300, random_state=g))
    out: list[Case] = []
    for name, df in [("estimated", None), ("fixed", 4.0)]:
        loc, shape, nu, ll = fit_t(heavy, df)
        output = {"location": loc, "scatter": shape, "df": np.array(nu), "logLikelihood": np.array(ll)}
        inputs = [heavy] if df is None else [heavy, np.array(df)]
        # Two optimisers stop at the same maximum to about the square root of their tolerances.
        out.append(case(f"fit/{name}", "tFit", inputs, output, rtol=1e-5, atol=1e-6))
    return out


def cases() -> list[Case]:
    return fit_cases()
