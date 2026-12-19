"""The kernel Fisher discriminant (Mika et al. 1999) against its definition: the between-class scatter B and the
within-class scatter N of the kernel's span from scikit-learn's `rbf_kernel`, the generalised eigenproblem
`B alpha = lambda (N + mu I) alpha` of `scipy.linalg.eigh`, and scikit-learn's `LinearDiscriminantAnalysis` on the
projections. The axes are fixed only up to an invertible map, so the class probabilities, which do not depend on it,
are compared."""

import numpy as np
import scipy
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics.pairwise import rbf_kernel

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def kernel_fisher_proba(x: FloatArray, y: FloatArray, held: FloatArray, gamma: float, mu: float) -> FloatArray:
    """The class probabilities of held rows under the kernel Fisher discriminant with k - 1 axes."""
    n = len(y)
    classes = np.unique(y)
    k = rbf_kernel(x, x, gamma=gamma)
    overall = k.mean(axis=1)
    between = np.zeros((n, n))
    within = np.zeros((n, n))
    for c in classes:
        cols = k[:, y == c]
        diff = cols.mean(axis=1) - overall
        between += cols.shape[1] * np.outer(diff, diff)
        centred = cols - cols.mean(axis=1, keepdims=True)
        within += centred @ centred.T
    _, vectors = eigh(between, within + mu * np.eye(n))
    alpha = vectors[:, ::-1][:, : len(classes) - 1]
    z = k @ alpha
    lda = LinearDiscriminantAnalysis(solver="lsqr").fit(z, y)
    return lda.predict_proba(rbf_kernel(held, x, gamma=gamma) @ alpha)


def cases() -> list[Case]:
    g = rng(1999)
    out: list[Case] = []
    # Two rings and three blobs: classes a line cannot separate, and a plain three-class problem.
    angles = g.uniform(0.0, 2.0 * np.pi, size=24)
    radius = np.where(np.arange(24) < 12, 0.5, 2.0) + 0.1 * g.normal(size=24)
    rings = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    ring_y = (np.arange(24) >= 12).astype(np.float64)
    centres = np.array([[0.0, 0.0], [2.5, 0.0], [0.0, 2.5]])
    blob_y = np.repeat(np.arange(3, dtype=np.float64), 8)
    blobs = centres[blob_y.astype(int)] + 0.8 * g.normal(size=(24, 2))
    held = g.uniform(-2.5, 3.0, size=(8, 2))
    for label, x, y in [("rings", rings, ring_y), ("blobs", blobs, blob_y)]:
        for gamma, mu in [(0.5, 1e-2), (1.0, 1e-1)]:
            out.append(
                case(
                    f"{label}/{gamma:g}/{mu:g}",
                    "kernelFisher",
                    [x, y, held],
                    {"proba": kernel_fisher_proba(x, y, held, gamma, mu)},
                    rtol=1e-6,
                    atol=1e-8,
                    gamma=gamma,
                    mu=mu,
                )
            )
    return out
