"""Deflationary FastICA on whitened data, against scikit-learn's `FastICA(whiten=False, algorithm='deflation')`.

The algorithm takes the whitened signals `[k, n]` and the initial unmixing matrix; with `whiten=False` scikit-learn
runs its `_ica_def` on the rows it is given, uncentred, so the two start from the same `z` and the same `w_init` and the
fixed-point iterates agree to rounding. The whitening is done here (the right singular vectors of the centred data,
scaled to unit variance, as scikit-learn's own).
"""

import warnings
from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.decomposition import FastICA

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def whitened(x: FloatArray, k: int) -> FloatArray:
    """Unit-variance, uncorrelated signals `[k, n]` from the data `[n, d]`."""
    centred = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centred.T, full_matrices=False)
    return np.asarray(vt[:k] * np.sqrt(len(x)), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(13)
    n, k = 400, 3
    sources = np.column_stack([g.laplace(size=n), g.uniform(-1.7, 1.7, size=n), g.standard_t(5, size=n)])
    x = sources @ g.normal(size=(3, 3))
    z = whitened(x, k)
    init = g.normal(size=(k, k))
    out: list[Case] = []
    for fun in ("logcosh", "exp", "cube"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The stubs type `whiten` as a string; False is how the data are declared already white.
            options: dict[str, Any] = {
                "n_components": k,
                "algorithm": "deflation",
                "whiten": False,
                "fun": fun,
                "w_init": init,
                "tol": 1e-6,
                "max_iter": 500,
            }
            ica = FastICA(**options).fit(z.T)
        out.append(
            case(
                f"deflation/{fun}",
                "fastIcaDeflation",
                [z, init],
                {"unmixing": np.asarray(ica.components_)},
                rtol=1e-6,
                atol=1e-7,
                fun=fun,
                tol=1e-6,
                maxIter=500,
            )
        )
    return out
