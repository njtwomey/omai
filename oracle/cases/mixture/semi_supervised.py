"""The semi-supervised Gaussian mixture against a direct maximisation: the same log likelihood (the joint density of
each labelled row and its class, the mixture density of each unlabelled row, down-weighted) maximised by scipy's BFGS
over the logits of the weights, the means and the log variances, started where EM starts. Diagonal covariances."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}


def _fit(x: FloatArray, y: NDArray[np.int64], alpha: float) -> dict[str, FloatArray]:
    d = x.shape[1]
    k = 2
    known = y >= 0
    total = float(known.sum() + alpha * (~known).sum())

    def unpack(v: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        log_w = np.asarray(v[:k] - logsumexp(v[:k]), dtype=np.float64)
        means = v[k : k + k * d].reshape(k, d)
        variances = np.exp(v[k + k * d :]).reshape(k, d)
        return log_w, means, variances

    rows = np.flatnonzero(known)

    def objective(v: FloatArray) -> float:
        log_w, means, variances = unpack(v)
        joint = np.stack(
            [log_w[c] + np.sum(norm.logpdf(x, means[c], np.sqrt(variances[c])), axis=1) for c in range(k)], axis=1
        )
        labelled = np.asarray(joint[rows, y[rows]], dtype=np.float64)
        unlabelled = np.asarray(logsumexp(joint[~known], axis=1), dtype=np.float64)
        return -float(np.sum(labelled) + alpha * np.sum(unlabelled)) / total

    start = np.concatenate(
        [
            np.log([np.mean(y[known] == c) for c in range(k)]),
            np.concatenate([x[y == c].mean(axis=0) for c in range(k)]),
            np.log(np.concatenate([x[y == c].var(axis=0) for c in range(k)])),
        ]
    )
    res = minimize(objective, start, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
    log_w, means, variances = unpack(np.asarray(res.x, dtype=np.float64))
    return {"weights": np.exp(log_w), "means": means, "variances": variances, "objective": np.asarray([-res.fun])}


def cases() -> list[Case]:
    out: list[Case] = []
    for seed in [3, 4]:
        g = rng(seed)
        truth = np.repeat([0, 1], 40)
        x = np.asarray(g.normal(size=(80, 2)) * np.where(truth[:, None] == 0, 1.0, 0.7) + truth[:, None] * 2.5)
        y = np.where(np.arange(80) % 10 == 0, truth, -1)
        for alpha in [1.0, 0.3]:
            out.append(
                case(
                    f"seed{seed}/alpha{alpha:g}",
                    "em",
                    [x, y],
                    _fit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64), alpha),
                    rtol=1e-4,
                    atol=1e-4,
                    alpha=alpha,
                )
            )
    return out
