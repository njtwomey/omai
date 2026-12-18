"""Sparse PCA against scikit-learn's `SparsePCA`, where the two share a convention.

omai's `alpha` is not scikit-learn's: it zeroes the loadings below a fraction of the largest (one sparse component per
step, found by thresholded power iteration), where scikit-learn's is the weight of an L1 penalty in an alternating
minimisation with a random start. The two are compared where they agree: with no sparsity the components span the
principal subspace of `PCA`; with the same components, `transform` is the same ridge least-squares projection of the
centred rows on them (scikit-learn's `ridge_alpha`); and on data of three variable groups each driven by one factor, the
sparse components of both are supported on the three groups (the supports are compared, up to the order of the
components, not the loadings).
"""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, sign_fixed
from sklearn.decomposition import PCA, SparsePCA

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def grouped_data(g: np.random.Generator, n: int) -> FloatArray:
    """Nine variables in three groups of three, each group driven by its own factor (with weights of unequal size)."""
    factors = g.normal(size=(n, 3)) * np.array([2.4, 1.8, 1.3])
    loadings = np.zeros((3, 9))
    loadings[0, 0:3] = [1.0, 0.8, 0.9]
    loadings[1, 3:6] = [0.9, 1.0, 0.7]
    loadings[2, 6:9] = [0.8, 0.9, 1.0]
    return np.asarray(factors @ loadings + 0.25 * g.normal(size=(n, 9)), dtype=np.float64)


def supports(components: FloatArray, tol: float) -> FloatArray:
    """The zero pattern of the components as 0/1 rows, ordered by the first variable each uses."""
    rows = (np.abs(components) > tol).astype(np.float64)
    order = sorted(range(len(rows)), key=lambda i: tuple(-rows[i]))
    return np.asarray(rows[order], dtype=np.float64)


def cases() -> list[Case]:
    g = rng(23)
    out: list[Case] = []
    x = grouped_data(g, 240)
    # With no sparsity, the principal subspace (and, being the exact deflated power iteration, the axes).
    pca = PCA(n_components=3, svd_solver="full").fit(x)
    out.append(
        case(
            "no-sparsity/principal-axes",
            "sparsePcaDense",
            [x],
            {"components": sign_fixed(np.asarray(pca.components_).T).T},
            rtol=1e-6,
            atol=1e-7,
            nComponents=3,
        )
    )
    # The same components, the same projection of the centred rows.
    # The stubs type `alpha` as an integer; it is the weight of the L1 penalty.
    options: dict[str, Any] = {
        "n_components": 3,
        "alpha": 0.6,
        "ridge_alpha": 0.05,
        "random_state": 0,
        "max_iter": 2000,
        "tol": 1e-9,
    }
    sparse = SparsePCA(**options).fit(x)
    held = grouped_data(g, 10)
    out.append(
        case(
            "transform/ridge-projection",
            "sparsePcaTransform",
            [np.asarray(sparse.components_), np.asarray(sparse.mean_), held],
            {"scores": np.asarray(sparse.transform(held))},
            rtol=1e-8,
            atol=1e-9,
            ridgeAlpha=0.05,
        )
    )
    # Both recover the three groups.
    ours = np.asarray(sparse.components_)
    assert np.all(np.sum(np.abs(ours) > 1e-8, axis=1) == 3), "scikit-learn should isolate three variables per component"
    out.append(
        case(
            "supports/three-groups",
            "sparsePcaSupports",
            [x],
            {"supports": supports(ours, 1e-8)},
            rtol=0.0,
            atol=0.0,
            nComponents=3,
            alpha=0.3,
        )
    )
    return out
