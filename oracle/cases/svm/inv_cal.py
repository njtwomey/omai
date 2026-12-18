"""Inverse calibration against the same regression solved two other ways: scikit-learn's SVR on the precomputed mean
kernel where every bag's tube is the same width (all proportions p or 1 - p), and scipy's SLSQP on the primal with one
tube per bag where they differ. The values are the fitted log odds at held-out points."""

import numpy as np
import scipy
import sklearn
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import LinearConstraint, minimize
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "sklearn": sklearn.__version__}

GAMMA = 0.5


def _primal(K: FloatArray, t: FloatArray, tube: FloatArray, C: float) -> tuple[FloatArray, float]:
    """The coefficients and intercept of the epsilon-SVR with one tube per sample, by its primal with slacks."""
    n = t.shape[0]
    zero = np.zeros((n, n))
    one = np.ones((n, 1))
    eye = np.eye(n)
    # K beta + b + xi >= t - tube and -(K beta + b) + xi* >= -t - tube.
    A = np.block([[K, one, eye, zero], [-K, -one, zero, eye]])
    lower = np.concatenate([t - tube, -t - tube])

    def objective(v: FloatArray) -> float:
        beta = v[:n]
        return float(0.5 * beta @ K @ beta + C * np.sum(v[n + 1 :]))

    def gradient(v: FloatArray) -> FloatArray:
        return np.asarray(np.concatenate([K @ v[:n], [0.0], np.full(2 * n, C)]), dtype=np.float64)

    start = np.zeros(3 * n + 1)
    start[n + 1 :] = np.abs(np.concatenate([t, t]))
    bounds = [(None, None)] * (n + 1) + [(0.0, None)] * (2 * n)
    res = minimize(
        objective,
        start,
        jac=gradient,
        bounds=bounds,
        constraints=[LinearConstraint(A, lower, np.inf)],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 5000},
    )
    assert res.success, res.message
    return np.asarray(res.x[:n], dtype=np.float64), float(res.x[n])


def _bags(
    seed: int, shares: list[float], size: int
) -> tuple[FloatArray, NDArray[np.int64], FloatArray, NDArray[np.int64]]:
    g = rng(seed)
    bags = np.repeat(np.arange(len(shares)), size)
    labels = np.concatenate([np.arange(size) < round(s * size) for s in shares]).astype(np.int64)
    x = np.asarray(g.normal(size=(len(bags), 2)) + 1.5 * labels[:, None], dtype=np.float64)
    proportions = np.asarray([[1 - s, s] for s in shares], dtype=np.float64)
    return x, bags, proportions, labels


def cases() -> list[Case]:
    out: list[Case] = []
    queries = np.asarray([[-1.0, -1.0], [0.0, 0.5], [0.75, 0.75], [1.5, 1.0], [3.0, 3.0]])
    settings = [
        ("symmetric", [0.2, 0.8, 0.2, 0.8, 0.8, 0.2], "sklearn"),
        ("varied", [0.1, 0.9, 0.3, 0.6, 0.5, 0.8], "slsqp"),
        ("varied/wide", [0.2, 0.7, 0.4, 0.9, 0.3, 0.6], "slsqp"),
    ]
    for seed, (name, shares, solver) in enumerate(settings):
        x, bags, proportions, _ = _bags(40 + seed, shares, 10)
        epsilon = 0.1 if name == "varied/wide" else 0.03
        # Large enough that some coefficient lies inside (0, C), which is what fixes the intercept.
        C = 8.0
        p = proportions[:, 1]
        t = np.asarray(np.log(p / (1 - p)), dtype=np.float64)
        tube = np.asarray(epsilon / (p * (1 - p)), dtype=np.float64)
        member = np.stack([(bags == b) / np.sum(bags == b) for b in range(len(shares))])
        K = np.asarray(member @ rbf_kernel(x, x, gamma=GAMMA) @ member.T, dtype=np.float64)
        cross = np.asarray(rbf_kernel(queries, x, gamma=GAMMA) @ member.T, dtype=np.float64)
        if solver == "sklearn":
            model = SVR(kernel="precomputed", C=C, epsilon=float(tube[0]), tol=1e-10).fit(K, t)
            f = np.asarray(model.predict(cross), dtype=np.float64)
        else:
            beta, intercept = _primal(K, t, tube, C)
            assert np.any((np.abs(beta) > 1e-3) & (np.abs(beta) < C - 1e-3)), "no free coefficient: b is not unique"
            f = np.asarray(cross @ beta + intercept, dtype=np.float64)
        out.append(
            case(
                name,
                "fit",
                [x, bags, proportions, queries],
                {"decision": f},
                rtol=1e-5,
                atol=1e-5,
                C=C,
                epsilon=epsilon,
                gamma=GAMMA,
            )
        )
    return out
