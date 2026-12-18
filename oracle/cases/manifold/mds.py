"""Classical MDS and SMACOF as algorithms, against scikit-learn and numpy.

Classical (Torgerson) MDS is the eigendecomposition of the double-centred squared dissimilarities, so for Euclidean
dissimilarities it is the principal component scores of the points (scikit-learn's PCA), and for any other
dissimilarities it is numpy's symmetric eigensolver with the negative eigenvalues clipped to zero. Columns of an
eigenvector basis are defined only up to sign, so both sides flip each column to make its largest entry positive.

SMACOF is scikit-learn's `smacof` from a given start. The configuration after m iterations is the result of
`max_iter=m` with a zero tolerance (it stops only if the stress rises, which the cases assert it does not), and the run
to convergence compares the configuration, the stress and the number of iterations. The non-metric form uses
dissimilarities with ties, so the isotonic regression has violations to pool; its first iteration uses the
dissimilarities themselves, as scikit-learn's.
"""

from importlib.metadata import version
from typing import Any, cast

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, sign_fixed
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import smacof

REFERENCE: dict[str, str] = {
    "scikit-learn": version("scikit-learn"),
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}


def double_centred(d: FloatArray) -> FloatArray:
    n = d.shape[0]
    j = np.eye(n) - np.ones((n, n)) / n
    return np.asarray(-0.5 * j @ (d**2) @ j, dtype=np.float64)


def torgerson(d: FloatArray, k: int) -> tuple[FloatArray, FloatArray]:
    """The classical embedding and the (clipped) top eigenvalues, from numpy's symmetric eigensolver."""
    values, vectors = eigh(double_centred(d))
    top = np.asarray(values[::-1][:k], dtype=np.float64)
    lead = np.asarray(vectors[:, ::-1][:, :k], dtype=np.float64)
    clipped = np.maximum(top, 0.0)
    return sign_fixed(lead * np.sqrt(clipped)), clipped


def raw_stress(x: FloatArray, d: FloatArray) -> float:
    """Half the sum over all ordered pairs of the squared gap between embedded distance and dissimilarity."""
    return float(0.5 * np.sum((squareform(pdist(x)) - d) ** 2))


def classical_cases() -> list[Case]:
    g = rng(21)
    out: list[Case] = []

    points = g.standard_normal((14, 4)) * np.array([3.0, 2.0, 1.0, 0.5])
    d = np.asarray(squareform(pdist(points)), dtype=np.float64)
    for k in (2, 3):
        pca: Any = PCA(n_components=k)
        scores = sign_fixed(np.asarray(pca.fit_transform(points), dtype=np.float64))
        embedding, values = torgerson(d, k)
        assert np.allclose(embedding, scores, atol=1e-10)
        out.append(
            case(
                f"classical/euclidean/k{k}",
                "classical",
                [d],
                {"embedding": scores, "stress": np.asarray([raw_stress(scores, d)]), "eigenvalues": values},
                rtol=1e-8,
                atol=1e-9,
                k=k,
            )
        )

    # Dissimilarities that are not Euclidean: some eigenvalues of the double-centred matrix are negative.
    far = np.asarray(squareform(pdist(g.standard_normal((9, 3))) ** 2.6), dtype=np.float64)
    values_all = eigh(double_centred(far), eigvals_only=True)
    assert values_all.min() < -1e-2
    # The centring makes one eigenvalue zero, ranked between the positive and the negative ones, so a case that
    # reaches the negative ones also keeps a column of the size of the square root of rounding (a looser atol).
    for k in (2, 3, 6):
        embedding, values = torgerson(far, k)
        kept = np.asarray(values_all[::-1][:k])
        assert np.sum(np.abs(kept) < 1e-3) == (1 if k == 6 else 0)
        out.append(
            case(
                f"classical/non-euclidean/k{k}",
                "classical",
                [far],
                {"embedding": embedding, "stress": np.asarray([raw_stress(embedding, far)]), "eigenvalues": values},
                rtol=1e-8,
                atol=1e-7 if k == 6 else 1e-9,
                k=k,
            )
        )
    return out


def run_smacof(
    d: FloatArray, init: FloatArray, metric: bool, max_iter: int, eps: float
) -> tuple[FloatArray, float, int]:
    options: dict[str, Any] = {
        "init": init,
        "n_init": 1,
        "metric": metric,
        "max_iter": max_iter,
        "eps": eps,
        "return_n_iter": True,
    }
    result = cast(Any, smacof)(d, normalized_stress=False, **options)
    return np.asarray(result[0], dtype=np.float64), float(result[1]), int(result[2])


def smacof_cases() -> list[Case]:
    g = rng(22)
    out: list[Case] = []
    points = g.standard_normal((16, 3))
    metric_d = np.asarray(squareform(pdist(points) ** 1.3), dtype=np.float64)
    ties_d = np.asarray(
        squareform(np.round(pdist(points) ** 1.5 + 0.1 * g.standard_normal(120), 1).clip(0.1)), dtype=np.float64
    )
    init = np.asarray(g.uniform(0, 1, (16, 2)), dtype=np.float64)

    for name, d, metric in (("metric", metric_d, True), ("nonmetric", ties_d, False)):
        for m in (1, 2, 5, 25):
            x, stress, ran = run_smacof(d, init, metric, m, 0.0)
            assert ran == m
            out.append(
                case(
                    f"smacof/{name}/steps{m}",
                    "steps",
                    [d, init],
                    {"embedding": x, "stress": np.asarray([stress])},
                    rtol=1e-8,
                    atol=1e-9,
                    metric=metric,
                    steps=m,
                )
            )
        x, stress, iterations = run_smacof(d, init, metric, 500, 1e-6)
        assert iterations < 500
        out.append(
            case(
                f"smacof/{name}/converged",
                "converged",
                [d, init],
                {"embedding": x, "stress": np.asarray([stress]), "iterations": np.asarray([float(iterations)])},
                rtol=1e-7,
                atol=1e-8,
                metric=metric,
                eps=1e-6,
            )
        )
    return out


def cases() -> list[Case]:
    return [*classical_cases(), *smacof_cases()]
