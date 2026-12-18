"""Random projections against scikit-learn: what does not depend on the random draw.

omai draws its matrices from its own keys, so a draw cannot equal scikit-learn's. What both fix is compared: the
Johnson-Lindenstrauss dimension chosen for `n_components='auto'`, the common magnitude of the nonzero entries of a
sparse projection (so the rule for the default density, 1/sqrt(d), too), the scale of a Gaussian projection (the mean
squared entry, 1/k, averaged over many scikit-learn draws) and the mean ratio of projected to original pairwise
distances, with the tolerances a draw of this size warrants.
"""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.spatial.distance import pdist
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def gaussian_projection(n_components: int, seed: int) -> GaussianRandomProjection:
    """The projection with a count of components; scikit-learn's stubs declare the argument as a string."""
    params: dict[str, Any] = {"n_components": n_components, "random_state": seed}
    return GaussianRandomProjection(**params)


def sparse_projection(n_components: int, density: float | None) -> SparseRandomProjection:
    """The sparse projection, with scikit-learn's default density when none is given."""
    params: dict[str, Any] = {
        "n_components": n_components,
        "density": "auto" if density is None else density,
        "random_state": 0,
    }
    return SparseRandomProjection(**params)


def mean_ratio(x: FloatArray, components: FloatArray) -> float:
    before = pdist(x)
    after = pdist(x @ components.T)
    return float(np.mean(after / before))


def cases() -> list[Case]:
    g = rng(5)
    out: list[Case] = []
    for n, eps in [(30, 0.5), (50, 0.4), (200, 0.6)]:
        x = g.normal(size=(n, 1500))
        auto = GaussianRandomProjection(n_components="auto", eps=eps, random_state=0).fit(x)
        out.append(
            case(
                f"auto-dim/n{n}-eps{eps}",
                "autoDimension",
                [x],
                {"nComponents": np.asarray([float(auto.n_components_)])},
                rtol=0.0,
                atol=0.0,
                eps=eps,
            )
        )
    d, k = 400, 60
    x = g.normal(size=(40, d))
    for density in (None, 0.1, 0.5):
        sparse = sparse_projection(k, density)
        r = sparse.fit(x).components_.toarray()
        magnitude = np.unique(np.abs(r[r != 0]))
        assert len(magnitude) == 1
        out.append(
            case(
                f"sparse-magnitude/density-{density}",
                "sparseMagnitude",
                [x],
                {"magnitude": np.asarray([magnitude[0]])},
                rtol=1e-12,
                atol=1e-14,
                nComponents=k,
                density=density,
            )
        )
        # The share of nonzero entries is a binomial count of 24 000 entries: a tenth is far above its standard error.
        out.append(
            case(
                f"sparse-density/density-{density}",
                "sparseDensity",
                [x],
                {"density": np.asarray([float(sparse.density_)])},
                rtol=0.1,
                atol=0.0,
                nComponents=k,
                density=density,
            )
        )
    gaussian_scale = np.mean([np.mean(gaussian_projection(k, seed).fit(x).components_ ** 2) * k for seed in range(30)])
    ratio = np.mean([mean_ratio(x, gaussian_projection(200, s).fit(x).components_) for s in range(10)])
    out.append(
        case(
            "gaussian/scale-and-distortion",
            "gaussianProjection",
            [x],
            {"scale": np.asarray([gaussian_scale]), "meanRatio": np.asarray([ratio])},
            rtol=0.05,
            atol=0.0,
            nComponents=k,
            nDistortion=200,
        )
    )
    return out
