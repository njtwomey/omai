"""POET (covariance/poet.ts): principal orthogonal complement thresholding (Fan, Liao and Mincheva 2013).

No installed library has it (the R package POET is not in the oracle's environment), so the reference is numpy written
out from the definition the library documents: the sample covariance S = X'X / n of the centred rows, its
eigendecomposition from numpy `eigh`, the number of factors K (given, or chosen by Ahn and Horenstein's eigenvalue
ratio or Bai and Ng's IC_p2), the low-rank part B B' with B = V_K sqrt(Lambda_K), and the residual S - B B'
thresholded off the diagonal on the correlation scale at constant * (1 / sqrt(p) + sqrt(log p / n)), by the soft,
hard, adaptive-lasso or SCAD rule, then scaled back. It guards the implementation against transcription errors, not
the published formula against itself."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}

TOL = {"rtol": 1e-9, "atol": 1e-11}

type Matrix = npt.NDArray[np.float64]


def threshold_rule(r: Matrix, level: float, rule: str) -> Matrix:
    """The entrywise rules of Bickel-Levina, Rothman et al. and Fan-Li, applied to a correlation matrix."""
    size = np.abs(r)
    soft = np.sign(r) * np.maximum(size - level, 0.0)
    if rule == "soft":
        return soft
    if rule == "hard":
        return np.where(size > level, r, 0.0)
    if rule == "adaptive":
        return r * np.maximum(1.0 - (level / np.maximum(size, 1e-300)) ** 2, 0.0)
    a = 3.7
    blend = ((a - 1) * r - np.sign(r) * a * level) / (a - 2)
    return np.where(size <= 2 * level, soft, np.where(size <= a * level, blend, r))


def poet(x: Matrix, selection: str, factors: int, constant: float, rule: str) -> tuple[Matrix, int, float, Matrix]:
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    values, vectors = np.linalg.eigh(s)
    values, vectors = values[::-1], vectors[:, ::-1]
    kmax = min(p - 1, max(1, min(n, p) // 2))
    if selection == "fixed":
        k = factors
    elif selection == "eigenvalue-ratio":
        k = 1 + int(np.argmax(values[:kmax] / values[1 : kmax + 1]))
    else:
        penalty = (n + p) / (n * p) * np.log(min(n, p))
        crit = [np.log(max(np.maximum(values[j:], 0).sum() / p, 1e-300)) + j * penalty for j in range(kmax + 1)]
        k = int(np.argmin(crit))
    loadings = vectors[:, :k] * np.sqrt(np.maximum(values[:k], 0))
    low = loadings @ loadings.T
    resid = s - low
    level = constant * (1 / np.sqrt(p) + np.sqrt(np.log(p) / n))
    root = np.sqrt(np.diag(resid))
    scale = np.outer(root, root)
    shrunk = threshold_rule(resid / scale, level, rule) * scale
    result = np.where(np.eye(p, dtype=bool), resid, shrunk)
    return low + result, k, level, values


def factor_rows(seed: int, n: int, p: int) -> Matrix:
    """Two strong common factors, a block of correlated noise and independent noise."""
    g = rng(seed)
    load = g.normal(size=(p, 2)) * np.array([2.0, 1.2])
    noise = g.normal(size=(n, p))
    noise[:, 0] += 0.8 * noise[:, 1]
    return np.asarray(g.normal(size=(n, 2)) @ load.T + noise + g.uniform(-1, 1, p), dtype=np.float64)


def cases() -> list[Case]:
    x = factor_rows(21, 100, 15)
    out: list[Case] = []
    settings = [
        ("ratio/soft", "eigenvalue-ratio", 1, 0.5, "soft"),
        ("ic/soft", "ic", 1, 0.5, "soft"),
        ("fixed3/hard", "fixed", 3, 0.5, "hard"),
        ("fixed2/adaptive", "fixed", 2, 0.4, "adaptive"),
        ("fixed2/scad", "fixed", 2, 0.25, "scad"),
        ("fixed1/soft/large", "fixed", 1, 1.5, "soft"),
    ]
    for name, selection, factors, constant, rule in settings:
        cov, k, level, values = poet(x, selection, factors, constant, rule)
        out.append(
            case(
                name,
                "poet",
                [x],
                {
                    "location": np.asarray(x.mean(axis=0)),
                    "covariance": cov,
                    "factors": np.asarray(float(k)),
                    "threshold": np.asarray(level),
                    "eigenvalues": values,
                },
                **TOL,
                selection=selection,
                factors=factors,
                constant=constant,
                rule=rule,
            )
        )
    return out
