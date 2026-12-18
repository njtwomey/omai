"""Oja's and Sanger's rules against scikit-learn's PCA.

The rules are stochastic gradient steps, but a batch that is the whole dataset makes each step the exact averaged
gradient, and with a large rate the axes converge geometrically to the principal subspace (subspace rule) or the
principal axes in order (Sanger's rule) from almost every start. The fitted parameters rotate the learned axes to the
principal axes inside their span, so they are `PCA`'s `components_` (largest entry of each row made positive) and
`explained_variance_`.
A stream of small batches with a decaying rate is compared at a looser tolerance: it wanders around the subspace by an
amount that falls with the rate.
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.decomposition import PCA

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def row_sign_fixed(a: FloatArray) -> FloatArray:
    """Flip each row so that its largest-magnitude entry is positive."""
    idx = np.argmax(np.abs(a), axis=1)
    sign = np.sign(a[np.arange(len(a)), idx])
    return np.asarray(a * sign[:, None], dtype=np.float64)


def cases() -> list[Case]:
    g = rng(3)
    n, d = 120, 5
    scales = np.array([3.0, 2.2, 1.6, 0.3, 0.2])
    x = (g.normal(size=(n, d)) * scales) @ np.linalg.qr(g.normal(size=(d, d)))[0] + 1.5
    out: list[Case] = []
    for k in (2, 3):
        pca = PCA(n_components=k, svd_solver="full").fit(x)
        expected = {
            "components": row_sign_fixed(np.asarray(pca.components_)),
            "variance": np.asarray(pca.explained_variance_),
            "ratio": np.asarray(pca.explained_variance_ratio_),
        }
        for rule in ("subspace", "sanger"):
            out.append(
                case(
                    f"full-batch/{rule}-{k}",
                    "ojaPca",
                    [x],
                    expected,
                    rtol=1e-6,
                    atol=1e-7,
                    nComponents=k,
                    rule=rule,
                    batchSize=n,
                    epochs=100,
                    rate=1.9,
                    decay=0.0,
                )
            )
    pca2 = PCA(n_components=2, svd_solver="full").fit(x)
    out.append(
        case(
            "stream/subspace-2",
            "ojaPca",
            [x],
            {
                "components": row_sign_fixed(np.asarray(pca2.components_)),
                "variance": np.asarray(pca2.explained_variance_),
                "ratio": np.asarray(pca2.explained_variance_ratio_),
            },
            rtol=5e-2,
            atol=5e-2,
            nComponents=2,
            rule="subspace",
            batchSize=10,
            epochs=100,
            rate=0.2,
            decay=0.02,
        )
    )
    return out
