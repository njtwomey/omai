"""The mean map against references: class means from bag proportions by numpy's least squares (plain and, for the
Laplacian mean map, stacked with the square root of the graph penalty), and, where every bag holds one class only and
the bags are equal in size, scikit-learn's logistic regression fitted to the labels, which the mean map then equals."""

import numpy as np
import scipy
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.linalg import cholesky
from sklearn.linear_model import LogisticRegression

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}


def _means(x: FloatArray, proportions: FloatArray, size: int) -> FloatArray:
    return np.asarray([x[b * size : (b + 1) * size].mean(axis=0) for b in range(len(proportions))], dtype=np.float64)


def _operator(x: FloatArray, proportions: FloatArray, size: int, gamma: float, graph: str) -> FloatArray:
    """The mean operator [d, classes] without the intercept row."""
    B = _means(x, proportions, size)
    J, C = proportions.shape
    share = np.full(J, 1 / J)
    prior = share @ proportions
    root = np.sqrt(share)[:, None]
    if gamma == 0:
        by_class = np.linalg.lstsq(root * proportions, root * B, rcond=None)[0]
    else:
        u = B if graph == "feature" else proportions
        d2 = np.sum((u[:, None, :] - u[None, :, :]) ** 2, axis=2)
        V = np.exp(-d2 / (d2.sum() / (J * (J - 1))))
        np.fill_diagonal(V, 0)
        L = np.kron(np.diag(V.sum(axis=1)) - V + 1e-6 * np.eye(J), np.eye(C))
        full = np.zeros((J, J * C))
        for j in range(J):
            full[j, j * C : (j + 1) * C] = proportions[j]
        A = np.vstack([root * full, np.sqrt(gamma) * np.asarray(cholesky(L), dtype=np.float64)])
        rhs = np.vstack([root * B, np.zeros((J * C, x.shape[1]))])
        each = np.linalg.lstsq(A, rhs, rcond=None)[0].reshape(J, C, x.shape[1])
        by_class = np.einsum("j,jc,jcf->cf", share, proportions, each) / prior[:, None]
    return np.asarray((prior[:, None] * by_class).T, dtype=np.float64)


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(11)
    size = 20
    centres = np.asarray([[0.0, 0.0], [2.5, 0.0], [0.0, 2.5]])

    # Pure bags: the mean map is logistic regression on the labels.
    pure = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    labels = np.repeat([0, 1, 2, 0, 1, 2], size)
    x = np.asarray(centres[labels] + g.normal(size=(len(labels), 2)), dtype=np.float64)
    queries = np.asarray([[0.0, 0.0], [2.0, 0.5], [0.5, 2.0], [1.0, 1.0]])
    for l2 in [0.01, 0.1]:
        design = np.column_stack([x, np.ones(len(x))])
        model = LogisticRegression(fit_intercept=False, C=1 / (len(x) * l2), tol=1e-12, max_iter=10000)
        model.fit(design, labels)
        proba = model.predict_proba(np.column_stack([queries, np.ones(len(queries))]))
        out.append(
            case(
                f"pure/l2={l2:g}",
                "fit",
                [x, np.repeat(np.arange(6), size), pure, queries],
                {"proba": np.asarray(proba, dtype=np.float64)},
                # The estimator stops at L-BFGS's default tolerance.
                rtol=1e-5,
                atol=1e-5,
                l2=l2,
            )
        )

    # Mixed bags: the operator estimated from the proportions.
    proportions = np.asarray(g.dirichlet(np.ones(3), size=8), dtype=np.float64)
    drawn = np.concatenate([g.choice(3, size=size, p=p) for p in proportions])
    z = np.asarray(centres[drawn] + g.normal(size=(len(drawn), 2)), dtype=np.float64)
    for gamma, graph in [(0.0, "feature"), (0.1, "feature"), (1.0, "proportion")]:
        out.append(
            case(
                f"mixed/gamma={gamma:g}/{graph}",
                "operator",
                [z, np.repeat(np.arange(8), size), proportions],
                {"operator": _operator(z, proportions, size, gamma, graph)},
                rtol=1e-8,
                atol=1e-8,
                gamma=gamma,
                graph=graph,
            )
        )
    return out
