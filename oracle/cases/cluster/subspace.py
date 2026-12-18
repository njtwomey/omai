"""The sparse self-representation of sparse subspace clustering against scikit-learn and scipy. Without the affine
constraint each row's coefficients are a lasso over the other rows (scikit-learn's Lasso with alpha = 1 / (lambda d));
with it, the same convex problem with the coefficients summing to one is solved by scipy's SLSQP on the positive and
negative parts."""

import numpy as np
import scipy
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import LinearConstraint, minimize
from sklearn.linear_model import Lasso

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def _lasso(x: FloatArray, lam: float) -> FloatArray:
    n, d = x.shape
    c = np.zeros((n, n))
    for i in range(n):
        others = np.delete(np.arange(n), i)
        model = Lasso(alpha=1.0 / (lam * d), fit_intercept=False, tol=1e-14, max_iter=200_000)
        c[i, others] = model.fit(x[others].T, x[i]).coef_
    return c


def _affine(x: FloatArray, lam: float) -> FloatArray:
    n = x.shape[0]
    c = np.zeros((n, n))
    for i in range(n):
        others = np.delete(np.arange(n), i)
        a = x[others].T
        m = others.size

        def objective(
            v: FloatArray, a: FloatArray = a, target: FloatArray = x[i], m: int = m
        ) -> tuple[float, FloatArray]:
            residual = a @ (v[:m] - v[m:]) - target
            gradient = lam * (a.T @ residual)
            value = float(v.sum() + 0.5 * lam * residual @ residual)
            return value, np.asarray(np.concatenate([1.0 + gradient, 1.0 - gradient]), dtype=np.float64)

        res = minimize(
            objective,
            np.full(2 * m, 0.5 / m),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, None)] * (2 * m),
            constraints=[LinearConstraint(np.concatenate([np.ones(m), -np.ones(m)])[None, :], 1.0, 1.0)],
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        c[i, others] = res.x[:m] - res.x[m:]
    return c


def cases() -> list[Case]:
    g = rng(23)
    x = np.asarray(g.normal(size=(12, 4)), dtype=np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    out: list[Case] = []
    for lam in [3.0, 20.0]:
        out.append(
            case(
                f"lasso/{lam:g}",
                "code",
                [x],
                {"coefficients": _lasso(x, lam)},
                rtol=1e-6,
                atol=1e-6,
                lam=lam,
                affine=False,
            )
        )
        out.append(
            case(
                f"affine/{lam:g}",
                "code",
                [x],
                {"coefficients": _affine(x, lam)},
                rtol=1e-5,
                atol=1e-5,
                lam=lam,
                affine=True,
            )
        )
    return out
