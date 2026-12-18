"""The import vector machine against scikit-learn's logistic regression and a greedy search written out.

The machine grows the expansion `f = sum_{j in S} c_j k(x_j, .) + b` of kernel logistic regression one row at a
time. With every row an import vector it is kernel logistic regression with the penalty `lambda/2 c'Kc`, which is
scikit-learn's `LogisticRegression(C = 1 / lambda)` on the Nystroem features with every row a landmark (as in
`classifiers.py`). For
fewer import vectors the oracle writes the greedy search out: each candidate row is added to the set, the penalised
negative log likelihood is minimised to convergence by Newton's method, and the row with the smallest value is kept.
omai refits each candidate with a few Newton steps, so the two can only differ when two candidates are nearly tied; the
dataset has clear gaps, and the stored order and fit are the oracle's.
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, uniform
from scipy.special import expit
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def klr_fit(k: FloatArray, t: FloatArray, cols: list[int], lam: float) -> tuple[FloatArray, float, float]:
    """Newton's method on sum softplus(f) - t f + lam/2 c'K_SS c, f = K[:, S] c + b; returns c, b and the objective."""
    a = np.column_stack([k[:, cols], np.ones(len(t))])
    penalty = np.zeros((len(cols) + 1, len(cols) + 1))
    penalty[:-1, :-1] = lam * k[np.ix_(cols, cols)]
    theta = np.zeros(len(cols) + 1)
    for _ in range(100):
        p = expit(a @ theta)
        grad = a.T @ (p - t) + penalty @ theta
        hess = a.T @ (a * (p * (1 - p))[:, None]) + penalty + 1e-10 * np.eye(len(theta))
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    f = a @ theta
    value = float(np.sum(np.logaddexp(0.0, f) - t * f) + 0.5 * theta @ penalty @ theta)
    return theta[:-1], float(theta[-1]), value


def cases() -> list[Case]:
    g = rng(11)
    n, lam, gamma = 24, 0.5, 0.4
    centres = np.array([[-1.0, 0.0], [1.0, 0.5]])
    labels = np.repeat([0.0, 1.0], n // 2)
    x = centres[labels.astype(int)] + 0.9 * g.normal(size=(n, 2))
    xt = uniform(g, (12, 2), -3.0, 3.0)
    k = rbf_kernel(x, x, gamma=gamma)
    kt = rbf_kernel(xt, x, gamma=gamma)
    out: list[Case] = []

    # Every row an import vector: kernel logistic regression, against scikit-learn.
    ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n, random_state=0).fit(x)
    model = LogisticRegression(C=1.0 / lam, tol=1e-12, max_iter=10000).fit(ny.transform(x), labels)
    out.append(
        case(
            "ivm/all-rows",
            "ivm",
            [x, labels, xt],
            {"decision": model.decision_function(ny.transform(xt)), "size": np.asarray([float(n)])},
            rtol=1e-5,
            atol=1e-6,
            gamma=gamma,
            lam=lam,
            nImport=n,
        )
    )

    # The greedy search to three and to six import vectors, written out with converged fits.
    for m in (3, 6):
        chosen: list[int] = []
        for _ in range(m):
            best = min((j for j in range(n) if j not in chosen), key=lambda j: klr_fit(k, labels, [*chosen, j], lam)[2])
            chosen.append(best)
        coef, intercept, _ = klr_fit(k, labels, chosen, lam)
        out.append(
            case(
                f"ivm/greedy-{m}",
                "ivm",
                [x, labels, xt],
                {
                    "centres": x[chosen],
                    "decision": kt[:, chosen] @ coef + intercept,
                    "size": np.asarray([float(m)]),
                },
                rtol=1e-5,
                atol=1e-6,
                gamma=gamma,
                lam=lam,
                nImport=m,
            )
        )
    return out
