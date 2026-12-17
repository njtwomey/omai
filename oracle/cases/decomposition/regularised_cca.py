"""Ridge-regularised canonical correlation analysis against scipy's generalised symmetric eigensolver: the pairs are the
eigenvectors of [[0, Cxy], [Cyx, 0]] w = rho [[Cxx + reg I, 0], [0, Cyy + reg I]] w with the largest eigenvalues, on
standardised blocks, and the correlations the variates reach are numpy's."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.linalg import block_diag, eigh

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}


def _standardised(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return (values - values.mean(axis=0)) / values.std(axis=0, ddof=1)


def _solve(x: NDArray[np.float64], y: NDArray[np.float64], reg: float, k: int) -> dict[str, NDArray[np.float64]]:
    zx, zy = _standardised(x), _standardised(y)
    n, p = zx.shape
    q = zy.shape[1]
    cxy = zx.T @ zy / (n - 1)
    cross = np.asarray(np.block([[np.zeros((p, p)), cxy], [cxy.T, np.zeros((q, q))]]), dtype=np.float64)
    blocks = block_diag(zx.T @ zx / (n - 1) + reg * np.eye(p), zy.T @ zy / (n - 1) + reg * np.eye(q))
    within = np.asarray(blocks, dtype=np.float64)
    values, vectors = eigh(cross, within)
    order = np.argsort(values)[::-1][:k]
    # An eigenvector has w' within w = 1, half of it from each block.
    a = np.asarray(vectors[:p, order] * np.sqrt(2.0), dtype=np.float64)
    b = np.asarray(vectors[p:, order] * np.sqrt(2.0), dtype=np.float64)
    sign = np.sign(a[np.abs(a).argmax(axis=0), np.arange(k)])
    a, b = a * sign, b * sign
    reached = np.array([np.corrcoef(zx @ a[:, j], zy @ b[:, j])[0, 1] for j in range(k)])
    return {"a": a, "b": b, "regularised": np.asarray(values[order], dtype=np.float64), "correlations": reached}


def cases() -> list[Case]:
    g = rng(4117)
    out: list[Case] = []
    for name, n, p, q in [("tall", 60, 4, 3), ("wide", 12, 15, 4)]:
        shared = g.normal(size=(n, 2))
        x = shared @ g.normal(size=(2, p)) + g.normal(size=(n, p))
        y = shared @ g.normal(size=(2, q)) + g.normal(size=(n, q))
        # Without a ridge a block with more columns than rows correlates perfectly whatever it holds.
        regs = [0.0, 0.1, 1.0] if p < n else [0.1, 1.0]
        for reg in regs:
            out.append(case(f"{name}/{reg}", "fit", [x, y], _solve(x, y, reg, 2), rtol=1e-8, atol=1e-8, reg=reg))
    return out
