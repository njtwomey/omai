"""Relevant component analysis against the reference algorithm of metric-learn's `RCA` (the package is not installed,
so its `fit` is written out with numpy and scipy, by a different route from the engine's: `np.cov`, the matrix
square root of scipy and, for fewer components, the Fisher step with `lstsq` and `eig`). The full map is canonical;
a map to fewer components is fixed up to a rotation, so the metric `A^T A` is compared.
"""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.linalg import sqrtm

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}


def inv_sqrtm(m: FloatArray) -> FloatArray:
    """The inverse of the principal square root of a symmetric positive definite matrix."""
    root: NDArray[np.float64] = np.real(np.asarray(sqrtm(m), dtype=np.complex128))
    return np.linalg.inv(root)


def chunked(g: np.random.Generator, sizes: list[int], loose: int, d: int) -> tuple[FloatArray, FloatArray]:
    """Chunklets of the given sizes about spread-out centres with correlated noise, then rows in no chunklet."""
    mix = g.normal(size=(d, d)) * 0.6 + np.diag(np.linspace(2.0, 0.4, d))
    xs: list[FloatArray] = []
    labels: list[FloatArray] = []
    for c, n in enumerate(sizes):
        centre = g.normal(size=d) * 4.0
        xs.append(centre + g.normal(size=(n, d)) @ mix)
        labels.append(np.full(n, float(c)))
    xs.append(g.normal(size=(loose, d)) * 3.0)
    labels.append(np.full(loose, -1.0))
    return np.vstack(xs), np.concatenate(labels)


def within(x: FloatArray, chunks: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The rows in chunklets, and their covariance about the mean of their own chunklet (divided by their number)."""
    keep = chunks != -1
    data = x[keep].copy()
    labels = chunks[keep]
    for c in np.unique(labels):
        data[labels == c] -= data[labels == c].mean(axis=0)
    return x[keep], np.atleast_2d(np.cov(data, rowvar=False, bias=True))


def full(x: FloatArray, chunks: FloatArray, epsilon: float) -> tuple[FloatArray, FloatArray]:
    """The whitening of the within-chunklet covariance plus epsilon, and that covariance."""
    _, inner = within(x, chunks)
    d = x.shape[1]
    return inv_sqrtm(inner + epsilon * np.eye(d)), inner


def reduced(x: FloatArray, chunks: FloatArray, dim: int) -> tuple[FloatArray, FloatArray]:
    """The Fisher step of metric-learn's RCA for fewer components, and the within-chunklet covariance."""
    kept, inner = within(x, chunks)
    total = np.atleast_2d(np.cov(kept, rowvar=False))
    tmp = np.linalg.lstsq(total, inner, rcond=None)[0]
    vals, vecs = np.linalg.eig(tmp)
    order = np.argsort(np.real(vals))[:dim]
    a: FloatArray = np.real(vecs[:, order])
    return inv_sqrtm(a.T @ inner @ a) @ a.T, inner


def cases() -> list[Case]:
    g = rng(7712)
    out: list[Case] = []
    for name, sizes, loose, d, epsilon in [
        ("full/3d", [4, 6, 5, 7, 5, 8, 6], 12, 3, 0.0),
        ("full/2d", [5, 5, 6, 4], 6, 2, 0.0),
        ("full/ridge", [3, 3], 4, 5, 0.1),
    ]:
        x, chunks = chunked(g, sizes, loose, d)
        a, inner = full(x, chunks, epsilon)
        out.append(
            case(
                name,
                "full",
                [x, chunks],
                {
                    "components": a,
                    "metric": a.T @ a,
                    "withinCovariance": inner,
                    "eigenvalues": np.sort(np.linalg.eigvalsh(inner))[::-1],
                },
                rtol=1e-8,
                atol=1e-9,
                epsilon=epsilon,
            )
        )
    for name, sizes, loose, d, dim in [
        ("reduced/4to2", [6, 7, 8, 6, 9, 7, 6, 8], 10, 4, 2),
        ("reduced/3to1", [7, 8, 9, 6, 8], 8, 3, 1),
    ]:
        x, chunks = chunked(g, sizes, loose, d)
        a, inner = reduced(x, chunks, dim)
        out.append(
            case(
                name,
                "reduced",
                [x, chunks],
                {"metric": a.T @ a, "withinCovariance": inner, "whitened": a @ inner @ a.T},
                rtol=1e-7,
                atol=1e-8,
                nComponents=dim,
            )
        )
    return out
