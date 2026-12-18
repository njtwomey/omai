"""The additive networks against the penalised models their objective defines, solved directly in numpy and scipy.

An additive network with fixed-knot P-spline terms is trained by gradient descent on n times the mean loss plus lambda
times the squared second differences of each spline's coefficients. Trained to convergence it minimises that objective,
which the oracle minimises exactly, with no network: the basis is the P-spline basis of Eilers and Marx (equally spaced
knots extended beyond the range, scipy's B-spline design matrix) and the penalty its second-difference matrix. Each term
is centred over the rows, as the network centres it, and the intercept is free, so the model is parameterised on the
sum-to-zero subspace of each spline (a full-rank problem). Three models:

- the Gaussian regressor: penalised least squares, one linear solve; its fitted values, centred term curves and the
  effective degrees of freedom of each term (the trace of its block of the influence matrix);
- the classifier: one logit per class, so only the difference of the two is identified, and minimising the penalty over
  the split of a given difference puts half of it in each class, which makes it the penalised binary logistic model with
  half the smoothness; Newton's method on that gives the class probabilities;
- the normal distribution with an additive mean (identity link) and an additive log standard deviation: the penalised
  maximum likelihood, by a quasi-Newton method on the analytic gradient.
"""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}

DEGREE = 3
INTERIOR = 4
ORDER = 2


def pspline(x: FloatArray) -> FloatArray:
    """The P-spline basis of one covariate: interior + degree + 1 cubic B-splines on equally spaced extended knots."""
    size = INTERIOR + DEGREE + 1
    intervals = size - DEGREE
    step = (float(x.max()) - float(x.min())) / intervals
    knots = float(x.min()) + step * np.arange(-DEGREE, intervals + DEGREE + 1)
    return np.asarray(BSpline.design_matrix(x, knots, DEGREE).toarray(), dtype=np.float64)


def centred_design(x: FloatArray) -> tuple[FloatArray, FloatArray, list[slice]]:
    """The intercept and each spline on the sum-to-zero subspace, with the penalty on that parameterisation."""
    n, d = x.shape
    size = INTERIOR + DEGREE + 1
    diff = np.diff(np.eye(size), n=ORDER, axis=0)
    roughness = diff.T @ diff
    columns = [np.ones((n, 1))]
    blocks: list[FloatArray] = []
    for j in range(d):
        basis = pspline(x[:, j])
        _, _, vt = np.linalg.svd(basis.sum(axis=0, keepdims=True))
        null = vt[1:].T
        columns.append(basis @ null)
        blocks.append(null.T @ roughness @ null)
    design = np.hstack(columns)
    penalty = np.zeros((design.shape[1], design.shape[1]))
    spans: list[slice] = []
    start = 1
    for block in blocks:
        width = block.shape[0]
        penalty[start : start + width, start : start + width] = block
        spans.append(slice(start, start + width))
        start += width
    return np.asarray(design, dtype=np.float64), penalty, spans


def centred_curves(design: FloatArray, theta: FloatArray, spans: list[slice]) -> FloatArray:
    curves = np.stack([design[:, s] @ theta[s] for s in spans], axis=1)
    return np.asarray(curves - curves.mean(axis=0), dtype=np.float64)


def regression_case() -> Case:
    g = rng(7001)
    n = 100
    x = g.uniform(0.0, 1.0, (n, 2))
    y = np.sin(2.0 * np.pi * x[:, 0]) + 1.5 * (x[:, 1] - 0.5) ** 2 + 0.25 * g.normal(size=n)
    lam = 5.0
    design, penalty, spans = centred_design(x)
    normal = design.T @ design + lam * penalty
    theta = np.linalg.solve(normal, design.T @ y)
    influence = np.linalg.solve(normal, design.T @ design)
    edf = np.asarray([float(np.trace(influence[s, s])) for s in spans])
    return case(
        "regressor/gaussian",
        "regressor",
        [x, y],
        {"fitted": design @ theta, "terms": centred_curves(design, theta, spans), "edf": edf},
        rtol=1e-5,
        atol=1e-6,
        lam=lam,
    )


def classifier_case() -> Case:
    g = rng(7002)
    n = 150
    x = g.uniform(0.0, 1.0, (n, 2))
    labels = (g.uniform(size=n) < expit(1.5 * np.sin(2.0 * np.pi * x[:, 0]) + 2.0 * (x[:, 1] - 0.5))).astype(np.float64)
    lam = 2.0
    design, penalty, _ = centred_design(x)
    # The penalty (lam / 2) theta' P theta has gradient lam P theta and Hessian lam P.
    stiffness = lam * penalty
    theta = np.zeros(design.shape[1])
    for _ in range(100):
        mu = expit(design @ theta)
        gradient = design.T @ (labels - mu) - stiffness @ theta
        hessian = design.T @ ((mu * (1.0 - mu))[:, None] * design) + stiffness
        step = np.linalg.solve(hessian, gradient)
        theta = theta + step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    else:
        raise AssertionError("Newton's method did not converge")
    p1 = expit(design @ theta)
    return case(
        "classifier/binary",
        "classifier",
        [x, labels],
        {"proba": np.stack([1.0 - p1, p1], axis=1)},
        rtol=1e-4,
        atol=1e-5,
        lam=lam,
    )


def distribution_case() -> Case:
    g = rng(7003)
    n = 150
    x = g.uniform(0.0, 1.0, (n, 2))
    mean = np.sin(2.0 * np.pi * x[:, 0]) + 0.8 * x[:, 1]
    sigma = np.exp(-1.2 + 1.0 * x[:, 1])
    y = mean + sigma * g.normal(size=n)
    lam = 1.0
    design, penalty, _ = centred_design(x)
    width = design.shape[1]

    def split(theta: FloatArray) -> tuple[FloatArray, FloatArray]:
        return theta[:width], theta[width:]

    def objective(theta: FloatArray) -> float:
        beta_mu, beta_sigma = split(theta)
        log_sigma = design @ beta_sigma
        resid = (y - design @ beta_mu) * np.exp(-log_sigma)
        nll = float(np.sum(log_sigma + 0.5 * resid**2))
        return nll + lam * float(beta_mu @ penalty @ beta_mu + beta_sigma @ penalty @ beta_sigma)

    def gradient(theta: FloatArray) -> FloatArray:
        beta_mu, beta_sigma = split(theta)
        inv = np.exp(-(design @ beta_sigma))
        resid = (y - design @ beta_mu) * inv
        grad_mu = -design.T @ (resid * inv) + 2.0 * lam * penalty @ beta_mu
        grad_sigma = design.T @ (1.0 - resid**2) + 2.0 * lam * penalty @ beta_sigma
        return np.asarray(np.concatenate([grad_mu, grad_sigma]), dtype=np.float64)

    def hessian(theta: FloatArray) -> FloatArray:
        beta_mu, beta_sigma = split(theta)
        inv = np.exp(-(design @ beta_sigma))
        resid = (y - design @ beta_mu) * inv
        mu_mu = design.T @ ((inv**2)[:, None] * design) + 2.0 * lam * penalty
        mu_sigma = design.T @ ((2.0 * resid * inv)[:, None] * design)
        sigma_sigma = design.T @ ((2.0 * resid**2)[:, None] * design) + 2.0 * lam * penalty
        return np.asarray(np.block([[mu_mu, mu_sigma], [mu_sigma.T, sigma_sigma]]), dtype=np.float64)

    start = np.zeros(2 * width)
    start[0] = float(y.mean())
    start[width] = float(np.log(y.std()))
    result = minimize(objective, start, jac=gradient, hess=hessian, method="trust-exact", options={"gtol": 1e-10})
    assert float(np.max(np.abs(gradient(np.asarray(result.x, dtype=np.float64))))) < 1e-8
    beta_mu, beta_sigma = split(np.asarray(result.x, dtype=np.float64))
    params = np.stack([design @ beta_mu, np.exp(design @ beta_sigma)], axis=1)
    return case(
        "distribution/normal",
        "distribution",
        [x, y],
        {"parameters": params},
        rtol=1e-4,
        atol=1e-5,
        lam=lam,
    )


def cases() -> list[Case]:
    return [regression_case(), classifier_case(), distribution_case()]
