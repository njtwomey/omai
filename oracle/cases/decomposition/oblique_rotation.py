"""Oblique factor rotations. Oblimin and geomin against statsmodels' gradient projection algorithm (the geomin criterion
is written here, as statsmodels has none). Promax as R's `stats::promax` defines it (a least-squares rotation of the
varimax loadings towards `v |v|^(m-1)`), from statsmodels' varimax and numpy's `lstsq`. Factors are put in a canonical
order and sign, which a rotation leaves free."""

import numpy as np
import statsmodels
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.multivariate.factor_rotation import rotate_factors
from statsmodels.multivariate.factor_rotation._gpa_rotation import GPA, oblimin_objective

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__, "numpy": np.__version__}


def _canonical(pattern: NDArray[np.float64], phi: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    sign = np.where(pattern.sum(axis=0) < 0, -1.0, 1.0)
    signed = pattern * sign
    order = np.argsort(-(signed**2).sum(axis=0), kind="stable")
    correlation = (phi * np.outer(sign, sign))[np.ix_(order, order)]
    ordered = signed[:, order]
    return {"pattern": ordered, "factorCorrelation": correlation, "structure": ordered @ correlation}


def _oblimin(a: NDArray[np.float64], gamma: float) -> dict[str, NDArray[np.float64]]:
    def vgq(
        L: NDArray[np.float64] | None = None,  # noqa: N803 (statsmodels' argument names)
        A: NDArray[np.float64] | None = None,  # noqa: N803
        T: NDArray[np.float64] | None = None,  # noqa: N803
    ) -> object:
        return oblimin_objective(L=L, A=A, T=T, gamma=gamma, return_gradient=True)

    pattern, phi, _, _ = GPA(a, vgQ=vgq, rotation_method="oblique", tol=1e-9, max_tries=5000)
    return _canonical(np.asarray(pattern, dtype=np.float64), np.asarray(phi, dtype=np.float64))


def _geomin(a: NDArray[np.float64], delta: float) -> dict[str, NDArray[np.float64]]:
    def vgq(
        L: NDArray[np.float64],  # noqa: N803 (statsmodels' argument names)
        A: NDArray[np.float64] | None = None,  # noqa: N803
        T: NDArray[np.float64] | None = None,  # noqa: N803
    ) -> tuple[float, NDArray[np.float64]]:
        k = L.shape[1]
        shifted = L**2 + delta
        means = np.exp(np.log(shifted).sum(axis=1) / k)
        return float(means.sum()), (2 / k) * (L / shifted) * means[:, None]

    pattern, phi, _, _ = GPA(a, vgQ=vgq, rotation_method="oblique", tol=1e-9, max_tries=5000)
    return _canonical(np.asarray(pattern, dtype=np.float64), np.asarray(phi, dtype=np.float64))


def _promax(a: NDArray[np.float64], power: float) -> dict[str, NDArray[np.float64]]:
    v, _ = rotate_factors(a, "varimax", algorithm="gpa", tol=1e-11, max_tries=5000)
    loadings = np.asarray(v, dtype=np.float64)
    target = loadings * np.abs(loadings) ** (power - 1)
    u = np.asarray(np.linalg.lstsq(loadings, target, rcond=None)[0], dtype=np.float64)
    u = u * np.sqrt(np.diag(np.linalg.inv(u.T @ u)))
    return _canonical(loadings @ u, np.asarray(np.linalg.inv(u.T @ u), dtype=np.float64))


def cases() -> list[Case]:
    g = rng(3107)
    out: list[Case] = []
    for name, d, k in [("two", 8, 2), ("three", 12, 3)]:
        # A simple structure with correlated factors, turned away from it.
        simple = np.zeros((d, k))
        for i in range(d):
            simple[i, i % k] = g.uniform(0.5, 0.9)
        simple += 0.05 * g.normal(size=(d, k))
        correlation = np.full((k, k), 0.35) + 0.65 * np.eye(k)
        turn, _ = np.linalg.qr(g.normal(size=(k, k)))
        a = simple @ np.linalg.cholesky(correlation) @ turn
        for gamma in [0.0, 0.5]:
            out.append(
                case(f"oblimin/{name}/{gamma}", "oblimin", [a], _oblimin(a, gamma), rtol=1e-5, atol=1e-5, gamma=gamma)
            )
        out.append(case(f"geomin/{name}", "geomin", [a], _geomin(a, 0.01), rtol=1e-5, atol=1e-5, delta=0.01))
        out.append(case(f"promax/{name}", "promax", [a], _promax(a, 4.0), rtol=1e-5, atol=1e-5, power=4.0))
    return out
