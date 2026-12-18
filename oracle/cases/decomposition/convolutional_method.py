"""The coding step of convolutional dictionary learning against scikit-learn's `Lasso`.

Convolutional dictionary learning alternates a coding step, the convolutional lasso
`1/2 |y - sum_k z_k * d_k|^2 + lambda sum_k |z_k|_1` for fixed filters, and a filter step. Learning the filters is not
convex and has no counterpart in scikit-learn, but the coding step is an ordinary lasso on the banded Toeplitz design
whose column (k, j) is filter k placed at offset j. That design is built here explicitly and solved by `Lasso`
(scikit-learn divides the squared error by the number of samples, so its `alpha` is `lambda / N`), to the stored
objective and maps. The filters are planted with sparse activations, so the minimiser is sparse and unique.
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.linear_model import Lasso

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def design(filters: FloatArray, n: int) -> FloatArray:
    """The `[n, K * M]` matrix of every shift of every filter, with `M = n - L + 1` shifts."""
    k, length = filters.shape
    m = n - length + 1
    a = np.zeros((n, k * m))
    for f in range(k):
        for j in range(m):
            a[j : j + length, f * m + j] = filters[f]
    return a


def cases() -> list[Case]:
    g = rng(12)
    out: list[Case] = []
    for name, n, k, length, lam in [
        ("one-filter", 40, 1, 5, 0.3),
        ("two-filters", 50, 2, 6, 0.5),
        ("weak-penalty", 50, 2, 6, 0.05),
    ]:
        filters = g.normal(size=(k, length))
        filters /= np.linalg.norm(filters, axis=1, keepdims=True)
        m = n - length + 1
        codes = np.zeros((k, m))
        for f in range(k):
            at = g.choice(m, size=4, replace=False)
            codes[f, at] = 2.0 * g.choice([-1.0, 1.0], size=4) * (1.0 + g.random(4))
        a = design(filters, n)
        y = a @ codes.reshape(-1) + 0.05 * g.normal(size=n)
        lasso = Lasso(alpha=lam / n, fit_intercept=False, tol=1e-14, max_iter=200000).fit(a, y)
        z = np.asarray(lasso.coef_)
        objective = 0.5 * float(np.sum((y - a @ z) ** 2)) + lam * float(np.sum(np.abs(z)))
        out.append(
            case(
                name,
                "convolutionalCode",
                [filters, y],
                {
                    "codes": z.reshape(k, m),
                    "objective": np.asarray([objective]),
                    "nonzeros": np.asarray([float(np.sum(z != 0))]),
                },
                rtol=1e-5,
                atol=1e-6,
                lam=lam,
            )
        )
    return out
