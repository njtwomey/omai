"""Bayesian logistic regression by the Laplace approximation (Bishop, PRML 4.5) against scikit-learn: the posterior mode
is scikit-learn's L2 logistic regression (C = 1, no separate intercept) on the design with the column of ones appended
and every column multiplied by the square root of its prior variance, whose coefficients times the same roots are the
mode of the Gaussian prior N(0, v_j) on each weight; the intercept is penalised by its own broad prior. The covariance
is the inverse of the Hessian Z' diag(p (1 - p)) Z + diag(1 / v) at the mode, the log evidence the Laplace estimate
log p(y | w) + log N(w | 0, V) + p/2 log 2 pi - 1/2 log det H, and the moderated probability MacKay's probit
approximation sigma(mu / sqrt(1 + pi s^2 / 8)), all formed with numpy."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def laplace(
    x: FloatArray, y: FloatArray, prior: FloatArray, intercept: bool
) -> tuple[FloatArray, FloatArray, float, float]:
    """The mode, the covariance, the log likelihood at the mode and the log evidence."""
    z = np.hstack([x, np.ones((x.shape[0], 1))]) if intercept else x
    scale = np.sqrt(prior)
    fit = LogisticRegression(C=1.0, fit_intercept=False, tol=1e-14, max_iter=10_000).fit(z * scale, y)
    w = np.asarray(fit.coef_, dtype=np.float64)[0] * scale
    eta = z @ w
    p = expit(eta)
    hessian = z.T @ (z * (p * (1 - p))[:, None]) + np.diag(1 / prior)
    covariance = np.linalg.inv(hessian)
    log_lik = float(np.sum(y * log_expit(eta) + (1 - y) * log_expit(-eta)))
    log_prior = float(-0.5 * np.sum(w * w / prior) - 0.5 * np.sum(np.log(2 * np.pi * prior)))
    _, logdet = np.linalg.slogdet(hessian)
    evidence = log_lik + log_prior + len(w) / 2 * np.log(2 * np.pi) - logdet / 2
    return w, covariance, log_lik, float(evidence)


def cases() -> list[Case]:
    g = rng(2006)
    n = 50
    x = g.normal(size=(n, 2))
    y = (g.uniform(size=n) < expit(0.4 + x @ np.array([1.5, -1.0]))).astype(np.float64)
    q = np.array([[0.0, 0.0], [1.0, -1.0], [4.0, 3.0], [-6.0, 2.0]])
    out: list[Case] = []
    for name, variance, intercept_variance, intercept in [
        ("default", 10.0, 100.0, True),
        ("tight", 0.5, 100.0, True),
        ("no-intercept", 2.0, 100.0, False),
    ]:
        prior = np.full(2, variance)
        if intercept:
            prior = np.append(prior, intercept_variance)
        w, covariance, log_lik, evidence = laplace(x, y, prior, intercept)
        zq = np.hstack([q, np.ones((q.shape[0], 1))]) if intercept else q
        mu = zq @ w
        s2 = np.einsum("ij,jk,ik->i", zq, covariance, zq)
        moderated = expit(mu / np.sqrt(1 + np.pi * s2 / 8))
        out.append(
            case(
                f"laplace/{name}",
                "laplace",
                [x, y, q],
                {
                    "mean": w,
                    "covariance": covariance,
                    "logLikelihood": np.asarray(log_lik),
                    "logEvidence": np.asarray(evidence),
                    "latentVariance": s2,
                    "proba": moderated,
                },
                rtol=1e-6,
                atol=1e-8,
                priorVariance=variance,
                interceptPriorVariance=intercept_variance,
                fitIntercept=intercept,
            )
        )
    return out
