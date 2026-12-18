"""The stepped kernel PLS algorithm against scikit-learn's PLSRegression.

With a linear kernel the deflated centred Gram matrix of kernel PLS is `X_k X_k'` of the deflated features of NIPALS, so
the unit score vectors of the algorithm are the columns of `x_scores_` normalised, up to sign, and the squared norm
of the targets left after k components is the squared residual of the k-component regression. Signs are fixed by
making each score vector's largest entry positive; the stored residual is `|Y - predict(X)|^2`.
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, sign_fixed
from sklearn.cross_decomposition import PLSRegression

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(21)
    out: list[Case] = []
    for q, n_components in [(1, 2), (1, 3), (2, 2), (2, 3)]:
        n, p = 22, 4
        latent = g.normal(size=(n, 2))
        x = latent @ g.normal(size=(2, p)) + 0.3 * g.normal(size=(n, p))
        y = latent @ g.normal(size=(2, q)) + 0.2 * g.normal(size=(n, q))
        y_input: FloatArray = y[:, 0] if q == 1 else y
        pls = PLSRegression(n_components=n_components, scale=False, tol=1e-14, max_iter=20000).fit(x, y_input)
        scores = np.asarray(pls.x_scores_, dtype=np.float64)
        unit = scores / np.linalg.norm(scores, axis=0, keepdims=True)
        residual = float(np.sum((y - np.asarray(pls.predict(x), dtype=np.float64).reshape(n, q)) ** 2))
        out.append(
            case(
                f"kernel-pls/q{q}-k{n_components}",
                "kernelPlsAlgorithm",
                [x, y_input],
                {"scores": sign_fixed(unit).T, "residual": np.asarray([residual])},
                rtol=1e-8,
                atol=1e-9,
                nComponents=n_components,
            )
        )
    return out
