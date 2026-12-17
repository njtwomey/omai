"""Entropy minimisation against the same objective, the labelled cross-entropy plus lambda times the unlabelled entropy
plus the L2 penalty, minimised from zero by scipy's BFGS with numerical gradients."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize
from scipy.special import log_softmax

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}


def _fit(x: FloatArray, y: NDArray[np.int64], lam: float, l2: float, classes: int) -> FloatArray:
    design = np.column_stack([x, np.ones(len(x))])
    known = np.flatnonzero(y >= 0)
    unknown = np.flatnonzero(y < 0)

    def objective(v: FloatArray) -> float:
        logp = np.asarray(log_softmax(design @ v.reshape(-1, classes), axis=1), dtype=np.float64)
        cross = -float(np.mean(logp[known, y[known]]))
        entropy = -float(np.mean(np.sum(np.exp(logp[unknown]) * logp[unknown], axis=1)))
        return cross + lam * entropy + 0.5 * l2 * float(v @ v)

    start = np.zeros(design.shape[1] * classes)
    res = minimize(objective, start, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
    weights = np.asarray(res.x, dtype=np.float64).reshape(-1, classes)
    return np.asarray(np.exp(log_softmax(design @ weights, axis=1)), dtype=np.float64)


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(21)
    for name, centres in [("two", [[0.0, 0.0], [5.0, 0.0]]), ("three", [[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])]:
        k = len(centres)
        truth = np.arange(60) % k
        x = np.asarray(np.asarray(centres)[truth] + g.normal(size=(60, 2)), dtype=np.float64)
        y = np.where(np.arange(60) < 2 * k, truth, -1)
        for lam in [0.3, 1.0]:
            out.append(
                case(
                    f"{name}/lambda={lam:g}",
                    "proba",
                    [x, y],
                    {"proba": _fit(x, np.asarray(y, dtype=np.int64), lam, 0.05, k)},
                    rtol=1e-4,
                    atol=1e-4,
                    lam=lam,
                    l2=0.05,
                )
            )
    return out
