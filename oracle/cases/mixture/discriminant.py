"""Mixture discriminant analysis against scikit-learn and scipy. With a covariance per class, each class's model is
scikit-learn's tied GaussianMixture, run for a fixed number of EM rounds from the same starting parameters. With one
pooled covariance (no scikit-learn class) it is EM written with scipy's multivariate normal densities. With one
subclass per class it is linear discriminant analysis."""

import warnings

import numpy as np
import scipy
import scipy.special as sp
import scipy.stats as st
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__}

K, R, ROUNDS, REG = 2, 2, 8, 1e-6


def _log_joint(x: FloatArray, weights: FloatArray, means: FloatArray, covariances: FloatArray) -> FloatArray:
    """log(weight) + log density of every row under every component, `[n, c]`."""
    columns = [
        np.log(w) + st.multivariate_normal(mean=mu, cov=cov).logpdf(x)
        for w, mu, cov in zip(weights, means, covariances, strict=True)
    ]
    return np.asarray(np.stack(columns, axis=1), dtype=np.float64)


def _proba(x: FloatArray, weights: FloatArray, means: FloatArray, covariances: FloatArray) -> FloatArray:
    """The class posteriors of a mixture whose components are listed class by class."""
    score = sp.logsumexp(_log_joint(x, weights, means, covariances).reshape(x.shape[0], K, R), axis=2)
    return np.asarray(sp.softmax(score, axis=1), dtype=np.float64)


def _m_step(x: FloatArray, resp: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Weights, means and the one shared covariance from responsibilities `[n, c]`."""
    nk = resp.sum(axis=0)
    means = (resp.T @ x) / nk[:, None]
    total = np.zeros((x.shape[1], x.shape[1]))
    for c in range(resp.shape[1]):
        away = x - means[c]
        total += (resp[:, c, None] * away).T @ away
    return nk / nk.sum(), means, total / nk.sum() + REG * np.eye(x.shape[1])


def cases() -> list[Case]:
    g = rng(53)
    centres = np.array([[[-3.0, 0.0], [3.0, 0.5]], [[0.0, 2.5], [0.5, -2.5]]])
    sizes = [[25, 35], [30, 20]]
    x = np.concatenate([g.normal(centres[k, r], [0.9, 0.8], size=(sizes[k][r], 2)) for k in range(K) for r in range(R)])
    y = np.concatenate([np.full(sum(sizes[k]), k) for k in range(K)]).astype(np.float64)
    # A start that is not the truth: every third row of a class goes to the other subclass.
    start = np.concatenate([np.full(sizes[k][r], r) for k in range(K) for r in range(R)])
    start[::3] = 1 - start[::3]
    held = g.normal(0.0, 3.0, size=(12, 2))
    component = (y * R + start).astype(np.int64)
    one_hot = np.eye(K * R)[component]
    out: list[Case] = []

    weights, means, shared = _m_step(x, one_hot)
    for _ in range(ROUNDS):
        joint = _log_joint(x, weights, means, np.repeat(shared[None], K * R, axis=0))
        joint = np.where(np.arange(K * R)[None, :] // R == y[:, None], joint, -np.inf)
        weights, means, shared = _m_step(x, np.asarray(sp.softmax(joint, axis=1), dtype=np.float64))
    covariances = np.repeat(shared[None], K * R, axis=0)
    out.append(
        case(
            "pooled",
            "mda",
            [x, y, start.astype(np.float64), held],
            {
                "weights": weights,
                "means": means,
                "covariances": covariances,
                "predictProba": _proba(held, weights, means, covariances),
            },
            rtol=1e-8,
            atol=1e-10,
            covariance="pooled",
        )
    )

    per_class: list[tuple[FloatArray, FloatArray, FloatArray]] = []
    for k in range(K):
        own = x[y == k]
        w0, mu0, cov0 = _m_step(own, np.eye(R)[start[y == k]])
        model = GaussianMixture(
            n_components=R,
            covariance_type="tied",
            weights_init=w0,
            means_init=mu0,
            precisions_init=np.linalg.inv(cov0),
            tol=0.0,
            max_iter=ROUNDS,
            reg_covar=REG,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(own)
        prior = float(np.mean(y == k))
        per_class.append(
            (
                prior * np.asarray(model.weights_, dtype=np.float64),
                np.asarray(model.means_, dtype=np.float64),
                np.repeat(np.asarray(model.covariances_, dtype=np.float64)[None], R, axis=0),
            )
        )
    weights = np.concatenate([p[0] for p in per_class])
    means = np.concatenate([p[1] for p in per_class])
    covariances = np.concatenate([p[2] for p in per_class])
    out.append(
        case(
            "class",
            "mda",
            [x, y, start.astype(np.float64), held],
            {
                "weights": weights,
                "means": means,
                "covariances": covariances,
                "predictProba": _proba(held, weights, means, covariances),
            },
            rtol=1e-8,
            atol=1e-10,
            covariance="class",
        )
    )

    lda = LinearDiscriminantAnalysis(solver="lsqr").fit(x, y)
    out.append(
        case(
            "one-subclass",
            "lda",
            [x, y, held],
            {"predictProba": lda.predict_proba(held)},
            rtol=1e-8,
            atol=1e-10,
        )
    )
    return out
