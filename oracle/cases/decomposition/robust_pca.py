"""Robust PCA against the convex program it solves, as cvxpy poses it.

Principal component pursuit is `minimise |L|_* + lambda |S|_1 subject to L + S = M`, a convex program with one optimum,
so any solver of it must reach the same split. cvxpy's interior-point solver (Clarabel, with tight tolerances) is the
reference; Clarabel reports this program as solved to reduced accuracy, so the stored split is checked in this module
against SCS to 1e-5. The first dataset is a rank-two matrix plus a few
large entries (exact recovery: the split is the planted one), the second adds dense noise, where the split is the
optimum of the program and not the plant.
"""

import cvxpy as cp
import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"cvxpy": getattr(cp, "__version__", ""), "numpy": np.__version__}


def pursuit(m: FloatArray, lam: float, solver: str) -> tuple[FloatArray, FloatArray]:
    low = cp.Variable(m.shape)
    sparse = cp.Variable(m.shape)
    problem = cp.Problem(cp.Minimize(cp.normNuc(low) + lam * cp.norm1(sparse)), [low + sparse == m])
    if solver == "CLARABEL":
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    else:
        problem.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    return np.asarray(low.value, dtype=np.float64), np.asarray(sparse.value, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(8)
    n, d, r = 20, 15, 2
    plant = g.normal(size=(n, r)) @ g.normal(size=(r, d))
    spikes = np.zeros((n, d))
    mask = g.random((n, d)) < 0.05
    spikes[mask] = 6.0 * g.choice([-1.0, 1.0], size=int(mask.sum())) * (0.7 + 0.6 * g.random(int(mask.sum())))
    out: list[Case] = []
    for name, m in [("exact-recovery", plant + spikes), ("noisy", plant + spikes + 0.05 * g.normal(size=(n, d)))]:
        lam = 1.0 / np.sqrt(max(n, d))
        low, sparse = pursuit(m, lam, "CLARABEL")
        low_scs, sparse_scs = pursuit(m, lam, "SCS")
        assert float(np.max(np.abs(low - low_scs))) < 1e-5 and float(np.max(np.abs(sparse - sparse_scs))) < 1e-5
        rank = int(np.sum(np.linalg.svd(low, compute_uv=False) > 1e-6))
        out.append(
            case(
                name,
                "robustPca",
                [m],
                {"low": low, "sparse": sparse, "rank": np.asarray([float(rank)])},
                rtol=1e-4,
                atol=1e-4,
                lam=lam,
            )
        )
    return out
