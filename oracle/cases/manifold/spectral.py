"""Diffusion maps against the construction of Coifman and Lafon (2006), written out in numpy and scipy.

scikit-learn has no diffusion map, so the reference follows the paper step by step and reaches the eigenvectors by a
different route from the estimator: the Gaussian kernel, the density normalisation k_a = k / (q_i q_j) with
q = (row sums of k)^alpha, the Markov matrix P = D^-1 k_a, and the right eigenvectors of P itself from scipy's general
(non-symmetric) eigensolver, scaled so that sum_i d_i psi_i^2 = 1. The estimator takes the symmetric conjugate
D^-1/2 k_a D^-1/2, so the two agree on the eigenvalues and, up to sign, on psi = D^-1/2 u. The embedding is
psi times the eigenvalue to the power of the diffusion time, the trivial eigenvector (eigenvalue 1) left out.

The kernel width is, when it is not given, a multiple of the median squared distance (the number of pairs here is
odd, so the median is a single entry). A sparse kernel keeps the symmetrised k-nearest-neighbour edges and the
diagonal; it is built from scikit-learn's neighbour graph. The data are a Gaussian cloud with unequal scales so that no
two of the leading eigenvalues are close (the eigenvectors are then determined up to sign).
"""

from importlib.metadata import version
from typing import Any

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, sign_fixed
from scipy.linalg import eig
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors

REFERENCE: dict[str, str] = {
    "scikit-learn": version("scikit-learn"),
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}


def diffusion(
    x: FloatArray,
    k: int,
    epsilon: float | None,
    bandwidth: float,
    time: float,
    alpha: float,
    n_neighbors: int | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    n = x.shape[0]
    d2 = np.asarray(squareform(pdist(x, "sqeuclidean")), dtype=np.float64)
    width = epsilon if epsilon is not None else bandwidth * float(np.median(d2[np.triu_indices(n, 1)]))
    kernel = np.exp(-d2 / width)
    if n_neighbors is not None:
        graph: Any = NearestNeighbors(n_neighbors=n_neighbors).fit(x).kneighbors_graph(mode="connectivity")
        adjacency = np.asarray(graph.toarray(), dtype=bool)
        keep = adjacency | adjacency.T | np.eye(n, dtype=bool)
        kernel = np.where(keep, kernel, 0.0)
    q = kernel.sum(axis=1) ** alpha
    normalised = kernel / np.outer(q, q)
    degree = normalised.sum(axis=1)
    markov = normalised / degree[:, None]
    values, vectors = eig(markov)
    order = np.argsort(-values.real)
    values = np.asarray(values.real[order], dtype=np.float64)
    vectors = np.asarray(vectors.real[:, order], dtype=np.float64)
    assert abs(values[0] - 1.0) < 1e-10
    gaps = np.abs(np.diff(values[: k + 2]))
    assert np.all(gaps > 1e-3)
    lead = vectors[:, 1 : k + 1]
    psi = lead / np.sqrt(np.sum(degree[:, None] * lead**2, axis=0))
    lam = values[1 : k + 1]
    return lam, sign_fixed(psi), sign_fixed(psi * lam**time)


def cases() -> list[Case]:
    g = rng(26)
    x = np.asarray(g.standard_normal((26, 3)) * np.array([2.0, 1.0, 0.5]), dtype=np.float64)
    setups: list[tuple[str, dict[str, Any]]] = [
        ("default", {"k": 2, "bandwidth": 1.0, "time": 1.0, "alpha": 1.0}),
        ("alpha0-time2", {"k": 3, "bandwidth": 0.5, "time": 2.0, "alpha": 0.0}),
        ("alpha-half-epsilon", {"k": 2, "epsilon": 3.0, "time": 3.0, "alpha": 0.5}),
        ("sparse-kernel", {"k": 2, "bandwidth": 1.0, "time": 1.0, "alpha": 1.0, "n_neighbors": 6}),
    ]
    out: list[Case] = []
    for name, setup in setups:
        lam, psi, embedding = diffusion(
            x,
            k=setup["k"],
            epsilon=setup.get("epsilon"),
            bandwidth=setup.get("bandwidth", 1.0),
            time=setup["time"],
            alpha=setup["alpha"],
            n_neighbors=setup.get("n_neighbors"),
        )
        out.append(
            case(
                f"diffusion/{name}",
                "diffusion",
                [x],
                {"eigenvalues": lam, "psi": psi, "embedding": embedding},
                rtol=1e-8,
                atol=1e-9,
                **setup,
            )
        )
    return out
