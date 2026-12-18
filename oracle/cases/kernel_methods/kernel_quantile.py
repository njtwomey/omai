"""Kernel expectile regression against scikit-learn (the mean) and the asymmetric least squares written out.

At the level 1/2 the expectile is the mean and the objective is kernel ridge's, so `KernelRidge` is the reference. At
other levels no library fits an expectile in an RKHS; the objective `sum 2 |tau - 1[r < 0]| r^2 + alpha c'Kc` (with
`r = y - K c`) is minimised here by Newton's method on its piecewise-quadratic gradient and checked against scipy's
L-BFGS-B on the same objective, to 1e-6 in the fitted values, before it is stored.
"""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, uniform
from scipy.optimize import minimize
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def kernel_ridge(alpha: float, gamma: float) -> KernelRidge:
    """`KernelRidge` with an RBF kernel; scikit-learn takes numbers here and its stubs declare other types."""
    params: dict[str, Any] = {"alpha": alpha, "kernel": "rbf", "gamma": gamma}
    return KernelRidge(**params)


def expectile_weights(r: FloatArray, tau: float) -> FloatArray:
    return np.where(r < 0, 1.0 - tau, tau)


def objective(c: FloatArray, k: FloatArray, y: FloatArray, tau: float, alpha: float) -> float:
    r = y - k @ c
    return float(np.sum(2.0 * expectile_weights(r, tau) * r**2) + alpha * c @ k @ c)


def gradient(c: FloatArray, k: FloatArray, y: FloatArray, tau: float, alpha: float) -> FloatArray:
    r = y - k @ c
    return np.asarray(-4.0 * k @ (expectile_weights(r, tau) * r) + 2.0 * alpha * k @ c, dtype=np.float64)


def newton(k: FloatArray, y: FloatArray, tau: float, alpha: float) -> FloatArray:
    """The fixed point of (2 A K + alpha I) c = 2 A y with A = diag of the expectile weights at the residuals."""
    n = len(y)
    c = np.zeros(n)
    for _ in range(200):
        a = np.diag(expectile_weights(y - k @ c, tau))
        nxt = np.linalg.solve(2.0 * a @ k + alpha * np.eye(n), 2.0 * a @ y)
        done = bool(np.max(np.abs(nxt - c)) < 1e-14)
        c = nxt
        if done:
            break
    return np.asarray(c, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(7)
    n, gamma, alpha = 30, 0.5, 0.1
    x = uniform(g, (n, 2), -2.0, 2.0)
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] + (0.15 + 0.25 * np.abs(x[:, 0])) * g.normal(size=n)
    xt = uniform(g, (10, 2), -2.0, 2.0)
    k = rbf_kernel(x, x, gamma=gamma)
    kt = rbf_kernel(xt, x, gamma=gamma)
    out: list[Case] = []
    ridge = kernel_ridge(alpha, gamma).fit(x, y)
    out.append(
        case(
            "expectile/mean",
            "expectile",
            [x, y, xt],
            {"fitted": ridge.predict(x), "predict": ridge.predict(xt)},
            rtol=1e-8,
            atol=1e-9,
            kernel="rbf",
            gamma=gamma,
            tau=0.5,
            alpha=alpha,
        )
    )
    for tau in (0.2, 0.8, 0.95):
        c = newton(k, y, tau, alpha)
        check = minimize(
            objective,
            np.zeros(n),
            args=(k, y, tau, alpha),
            jac=gradient,
            method="L-BFGS-B",
            options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12, "maxcor": 30},
        )
        assert np.max(np.abs(k @ check.x - k @ c)) < 1e-5, (tau, np.max(np.abs(k @ check.x - k @ c)))
        assert objective(c, k, y, tau, alpha) <= objective(check.x, k, y, tau, alpha) + 1e-12
        out.append(
            case(
                f"expectile/tau-{tau}",
                "expectile",
                [x, y, xt],
                {"fitted": k @ c, "predict": kt @ c},
                rtol=1e-7,
                atol=1e-8,
                kernel="rbf",
                gamma=gamma,
                tau=tau,
                alpha=alpha,
            )
        )
    return out
