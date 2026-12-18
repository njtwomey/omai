"""Multiple kernel learning against numpy and scipy.

The SimpleMKL-style criterion of omai is the optimal ridge loss of the combined kernel, `lambda y' (sum_k w_k K_k +
lambda I)^(-1) y`, with the weights the softmax of the unknowns. No library fits it, so the criterion is written out
here: its values at given unknowns are compared to 1e-10, and the minimiser (found by BFGS in scipy, whose weights lie
inside the simplex for this dataset) to the tolerance of the solvers. The gradient is not a fixture; omai takes it by
automatic differentiation.
"""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics.pairwise import linear_kernel, rbf_kernel

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def criterion(u: FloatArray, grams: FloatArray, y: FloatArray, lam: float) -> float:
    k = np.tensordot(softmax(u), grams, axes=1)
    return float(lam * y @ np.linalg.solve(k + lam * np.eye(len(y)), y))


def cases() -> list[Case]:
    g = rng(5)
    n, lam = 30, 0.1
    x = np.sort(g.uniform(-2, 2, size=(n, 1)), axis=0)
    grams = np.stack([rbf_kernel(x, x, gamma=0.8), rbf_kernel(x, x, gamma=6.0), linear_kernel(x, x)])
    truth = 0.5 * grams[0] + 0.25 * grams[1] + 0.25 * grams[2] + 1e-8 * np.eye(n)
    y = np.linalg.cholesky(truth) @ g.normal(size=n) + 0.05 * g.normal(size=n)
    unknowns = g.normal(size=(4, 3))
    values = np.asarray([criterion(u, grams, y, lam) for u in unknowns])
    best = minimize(criterion, np.zeros(3), args=(grams, y, lam), method="BFGS", options={"gtol": 1e-12})
    weights = softmax(best.x)
    assert float(np.min(weights)) > 0.1
    return [
        case("criterion", "mklCriterion", [grams, y, unknowns], {"values": values}, rtol=1e-10, atol=1e-12, lam=lam),
        case(
            "minimiser",
            "mklMinimiser",
            [grams, y],
            {"weights": weights, "objective": np.asarray([best.fun])},
            rtol=1e-4,
            atol=1e-5,
            lam=lam,
        ),
    ]
