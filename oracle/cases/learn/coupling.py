"""Coupling pairwise probabilities: the exact solution of Wu, Lin and Weng's second method is numpy's solution of its
linear system, and Hastie and Tibshirani's fixed point is the weighted Bradley-Terry maximum likelihood, found here by
scipy's BFGS on the log strengths."""

import numpy as np
import scipy
import scipy.special as sp
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}


def _exact(r: FloatArray) -> FloatArray:
    k = r.shape[0]
    q = -r.T * r
    np.fill_diagonal(q, (r**2).sum(axis=0) - np.diag(r) ** 2)
    system = np.block([[q, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    return np.asarray(np.linalg.solve(system, np.concatenate([np.zeros(k), [1.0]]))[:k], dtype=np.float64)


def _bradley_terry(r: FloatArray, n: FloatArray) -> FloatArray:
    k = r.shape[0]
    off = ~np.eye(k, dtype=bool)

    def objective(free: FloatArray) -> tuple[float, FloatArray]:
        s = np.concatenate([free, [0.0]])
        away = s[:, None] - s[None, :]
        nll = -float(np.sum((n * r * sp.log_expit(away))[off]))
        gradient = -np.sum(np.where(off, n * (r - sp.expit(away)), 0.0), axis=1)
        return nll, np.asarray(gradient[: k - 1], dtype=np.float64)

    res = minimize(objective, np.zeros(k - 1), jac=True, method="BFGS", options={"gtol": 1e-12})
    return np.asarray(sp.softmax(np.concatenate([res.x, [0.0]])), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(17)
    out: list[Case] = []
    for k in [2, 3, 5, 8]:
        r = np.zeros((k, k))
        n = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                r[i, j] = g.uniform(0.05, 0.95)
                r[j, i] = 1.0 - r[i, j]
                n[i, j] = n[j, i] = float(g.integers(5, 60))
        out.append(case(f"exact/{k}", "exact", [r], {"p": _exact(r)}, rtol=1e-9, atol=1e-10))
        out.append(
            case(f"bradley-terry/{k}", "bradleyTerry", [r, n], {"p": _bradley_terry(r, n)}, rtol=1e-6, atol=1e-7)
        )
    return out
