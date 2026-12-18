"""Spectral cleaning of a correlation matrix (covariance/spectral.ts): denoising by the Marchenko-Pastur edge, detoning
(Lopez de Prado 2020) and both.

No installed library has it, so the reference is numpy and scipy written out from the definition the library
documents: the sample covariance S = X'X / n of the centred rows, its correlation matrix C = D^-1 S D^-1 and the
eigendecomposition of C from numpy `eigh`; the noise variance (given, or the median eigenvalue over the median of the
unit-variance Marchenko-Pastur law of the aspect ratio p / n, which scipy's `quad` and `brentq` find from the
density); the bulk edge variance (1 + sqrt(ratio))^2; the eigenvalues above the edge (times 1 + margin) kept and the
rest replaced by their mean, a target or zero; detoning sets the leading eigenvalues to zero; the matrix is rebuilt
from the eigenvectors, rescaled to a unit diagonal and back to a covariance by D. It guards the implementation against
transcription errors."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.integrate import quad
from scipy.optimize import brentq

REFERENCE: dict[str, str] = {"numpy": np.__version__}

# The variance estimated from the Marchenko-Pastur median is found by the library's quantile to about 1e-9.
TOL = {"rtol": 1e-6, "atol": 1e-9}
EXACT = {"rtol": 1e-9, "atol": 1e-11}

type Matrix = npt.NDArray[np.float64]


def marchenko_pastur_median(ratio: float) -> float:
    """The median of the unit-variance Marchenko-Pastur law with aspect ratio at most one."""
    lo, hi = (1 - np.sqrt(ratio)) ** 2, (1 + np.sqrt(ratio)) ** 2

    def density(t: float) -> float:
        return float(np.sqrt(max((hi - t) * (t - lo), 0.0)) / (2 * np.pi * ratio * t))

    return float(brentq(lambda m: quad(density, lo, m, epsabs=1e-12, epsrel=1e-12)[0] - 0.5, lo, hi, xtol=1e-13))


def to_correlation(m: Matrix) -> Matrix:
    root = np.sqrt(np.diag(m))
    out = np.clip(m / np.outer(root, root), -1.0, 1.0)
    np.fill_diagonal(out, 1.0)
    return np.asarray(out)


def clean(
    x: Matrix, method: str, noise: str, variance: float, margin: float, components: int
) -> dict[str, Matrix | float]:
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    scale = np.sqrt(np.diag(s))
    corr = s / np.outer(scale, scale)
    ratio = p / n
    values, vectors = np.linalg.eigh(corr)
    values, vectors = values[::-1], vectors[:, ::-1]
    var = variance if variance > 0 else float(np.median(values) / marchenko_pastur_median(ratio))
    edge = var * (1 + np.sqrt(ratio)) ** 2
    cleaned = corr
    n_signal = 0
    if method != "detone":
        n_signal = int((values > edge * (1 + margin)).sum())
        bulk = values[n_signal:]
        replacement = 0.0 if noise == "zero" else float(bulk.mean()) if noise == "constant" else var
        kept = np.where(np.arange(p) < n_signal, values, replacement)
        cleaned = to_correlation((vectors * kept) @ vectors.T)
    if method != "denoise":
        v2, w2 = np.linalg.eigh(cleaned)
        v2, w2 = v2[::-1], w2[:, ::-1]
        cleaned = to_correlation((w2 * np.where(np.arange(p) < min(components, p - 1), 0.0, v2)) @ w2.T)
    cov = cleaned * np.outer(scale, scale)
    return {"covariance": cov, "nSignal": float(n_signal), "variance": var, "edge": edge, "ratio": ratio}


def factor_rows(seed: int, n: int, p: int) -> Matrix:
    """Two common factors over independent noise, with distinct column scales."""
    g = rng(seed)
    load = g.normal(size=(p, 2)) * np.array([1.4, 0.9])
    return np.asarray(
        (g.normal(size=(n, 2)) @ load.T + g.normal(size=(n, p))) * g.uniform(0.5, 2.0, p) + g.uniform(-1, 1, p),
        dtype=np.float64,
    )


def cases() -> list[Case]:
    x = factor_rows(33, 150, 24)
    held = factor_rows(33, 190, 24)[150:]
    out: list[Case] = []
    settings = [
        ("denoise/constant", "denoise", "constant", 0.0, 0.0, 1),
        ("denoise/zero/given", "denoise", "zero", 0.8, 0.1, 1),
        ("denoise/target/given", "denoise", "target", 0.9, 0.0, 1),
        ("detone/1", "detone", "constant", 0.0, 0.0, 1),
        ("detone/2", "detone", "constant", 0.0, 0.0, 2),
        ("denoise-detone/1", "denoise-detone", "constant", 0.0, 0.0, 1),
    ]
    for name, method, noise, variance, margin, components in settings:
        res = clean(x, method, noise, variance, margin, components)
        cov = np.asarray(res["covariance"])
        loc = np.asarray(x.mean(axis=0))
        outputs: dict[str, Matrix | float] = {"location": loc, "covariance": cov}
        # A singular result (zeroed or removed eigenvalues) has no stable pseudo-inverse to compare.
        if method == "denoise" and noise != "zero":
            outputs["precision"] = np.linalg.inv(cov)
            outputs["mahalanobis"] = np.einsum("ij,jk,ik->i", held - loc, np.linalg.inv(cov), held - loc)
        outputs["nSignal"] = np.asarray(res["nSignal"])
        outputs["variance"] = np.asarray(res["variance"])
        outputs["edge"] = np.asarray(res["edge"])
        out.append(
            case(
                name,
                "spectral",
                [x, held],
                outputs,
                **(TOL if variance == 0.0 else EXACT),
                method=method,
                noise=noise,
                variance=variance,
                margin=margin,
                components=components,
            )
        )
    return out
