"""EM for a mixture of linear experts (`mixtureOfExpertsAlgorithm`) against a numpy and scipy transcription.

No installed library fits a mixture of experts. The reference is the algorithm written out: the E-step is the posterior
of each expert for each row under a softmax gate and linear-Gaussian experts; the M-step refits every expert by
weighted least squares (numpy `lstsq` on the rows scaled by the square roots of the responsibilities) with the noise
variance `sum r_ik (y_i - mu_ik)^2 / sum r_ik` floored at a share of the variance of the targets, and the gate by
maximising `sum r_ik log g_k(x_i) - ridge / 2 sum w_ku^2` (the feature weights only, the last expert's row held at
zero) with scipy's L-BFGS-B. The engine moves the gate by a few damped Newton steps per iteration, so it is run with
enough of them for the gate to reach its optimum and the iterations are exact EM. Each case runs a fixed number of
iterations from given parameters and compares the parameters, the mean log likelihood of the iteration and the
responsibilities."""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize
from scipy.special import logsumexp

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

MIN_VARIANCE = 1e-4


def gate_log_probs(design: FloatArray, gate: FloatArray) -> FloatArray:
    """The log of the softmax gate at every row, `[n, k]`."""
    eta = design @ gate.T
    return np.asarray(eta - logsumexp(eta, axis=1, keepdims=True), dtype=np.float64)


def fit_gate(design: FloatArray, resp: FloatArray, gate: FloatArray, ridge: float) -> FloatArray:
    """The gate that maximises the weighted multinomial log likelihood less the ridge penalty, last row zero."""
    k = resp.shape[1]
    q = design.shape[1]
    free = k - 1
    if free == 0:
        return np.zeros((1, q))

    def negative(flat: FloatArray) -> tuple[float, FloatArray]:
        w = np.vstack([flat.reshape(free, q), np.zeros((1, q))])
        log_p = gate_log_probs(design, w)
        value = float(np.sum(resp * log_p) - 0.5 * ridge * np.sum(w[:, 1:] ** 2))
        grad = (resp - np.exp(log_p))[:, :free].T @ design
        grad[:, 1:] -= ridge * w[:free, 1:]
        return -value, -grad.ravel()

    result = minimize(
        negative,
        gate[:free].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100000, "maxfun": 100000, "ftol": 1e-16, "gtol": 1e-12},
    )
    return np.vstack([np.asarray(result.x, dtype=np.float64).reshape(free, q), np.zeros((1, q))])


def weighted_least_squares(design: FloatArray, y: FloatArray, weights: FloatArray) -> FloatArray:
    """The coefficients that minimise the weighted sum of squared residuals."""
    root = np.sqrt(weights)
    solution, *_ = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)
    return np.asarray(solution, dtype=np.float64)


def e_step(
    design: FloatArray, y: FloatArray, gate: FloatArray, experts: FloatArray, variances: FloatArray
) -> tuple[FloatArray, float]:
    """The responsibilities and the mean log density of the rows under the mixture."""
    mu = design @ experts.T
    log_joint = (
        gate_log_probs(design, gate) - 0.5 * np.log(2 * np.pi * variances) - (y[:, None] - mu) ** 2 / (2 * variances)
    )
    log_norm = logsumexp(log_joint, axis=1)
    return np.exp(log_joint - log_norm[:, None]), float(np.mean(log_norm))


def em(
    x: FloatArray, y: FloatArray, gate: FloatArray, experts: FloatArray, variances: FloatArray, ridge: float, steps: int
) -> dict[str, FloatArray]:
    """`steps` iterations of exact EM; the log likelihood and responsibilities are those of the last E-step."""
    design = np.column_stack([np.ones(x.shape[0]), x])
    floor = max(1e-12, MIN_VARIANCE * float(np.var(y)))
    gate = gate - gate[-1]
    resp = np.zeros((x.shape[0], gate.shape[0]))
    ll = 0.0
    for _ in range(steps):
        resp, ll = e_step(design, y, gate, experts, variances)
        experts = np.vstack([weighted_least_squares(design, y, resp[:, j]) for j in range(gate.shape[0])])
        residual = y[:, None] - design @ experts.T
        variances = np.maximum(floor, np.sum(resp * residual**2, axis=0) / np.sum(resp, axis=0))
        gate = fit_gate(design, resp, gate, ridge)
    return {
        "gate": gate,
        "experts": experts,
        "variances": variances,
        "logLikelihood": np.array(ll),
        "resp": resp,
    }


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(53)
    # Two experts on a line: the gate is a logistic function of x, and the lines cross.
    n = 80
    x1 = g.uniform(-3.0, 3.0, size=(n, 1))
    pick1 = g.uniform(size=n) < 1.0 / (1.0 + np.exp(-2.0 * x1[:, 0]))
    y1 = np.where(pick1, 1.0 + 2.0 * x1[:, 0], -1.0 - 0.5 * x1[:, 0]) + 0.3 * g.normal(size=n)
    start1 = (
        np.array([[0.2, 1.0], [0.0, 0.0]]),
        np.array([[0.5, 1.5], [-0.5, -1.0]]),
        np.array([1.0, 1.0]),
    )
    # Three experts on a plane.
    m = 90
    x2 = g.uniform(-2.0, 2.0, size=(m, 2))
    pick2 = np.where(x2[:, 0] < -0.7, 0, np.where(x2[:, 1] > 0.3, 1, 2))
    slopes = np.array([[1.0, 2.0, -1.0], [-2.0, 0.5, 1.5], [0.5, -1.0, -2.0]])
    y2 = np.sum(slopes[pick2] * np.column_stack([np.ones(m), x2]), axis=1) + 0.25 * g.normal(size=m)
    start2 = (
        np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
        slopes + 0.4 * g.normal(size=(3, 3)),
        np.array([0.8, 0.8, 0.8]),
    )
    for name, x, y, start in [("line2", x1, y1, start1), ("plane3", x2, y2, start2)]:
        for steps in [1, 3, 15]:
            for ridge in [0.01, 0.5]:
                gate, experts, variances = start
                result = em(x, y, gate, experts, variances, ridge, steps)
                out.append(
                    case(
                        f"{name}/steps{steps}/ridge{ridge}",
                        "moe",
                        [x, y, gate - gate[-1], experts, variances],
                        result,
                        rtol=1e-6,
                        atol=1e-7,
                        steps=steps,
                        ridge=ridge,
                    )
                )
    return out
