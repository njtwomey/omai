"""Fuzzy c-means against Bezdek's algorithm written out in numpy.

scikit-learn has no fuzzy c-means and scikit-fuzzy is not part of the oracle's environment, so the reference is the
textbook alternation: memberships `u_ik = 1 / sum_j (d_ik / d_jk)^(2 / (m - 1))` from the centres, centres as the
`u^m`-weighted means, until the largest move of a centre falls below the tolerance (1e-12 here, far inside the
fixture's 1e-8). The blobs overlap, so the memberships are properly fuzzy. The clusters are listed by the first row
whose strongest membership is in them, so that a run from another start compares.
"""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def memberships(x: FloatArray, centres: FloatArray, m: float) -> FloatArray:
    d2 = np.sum((x[:, None, :] - centres[None, :, :]) ** 2, axis=2)
    on_centre = np.any(d2 == 0.0, axis=1)
    safe = np.where(d2 == 0.0, 1.0, d2)
    ratio = (safe[:, :, None] / safe[:, None, :]) ** (1.0 / (m - 1.0))
    u = 1.0 / ratio.sum(axis=2)
    # A row on a centre belongs wholly to it.
    u[on_centre] = (d2[on_centre] == 0.0).astype(np.float64)
    return np.asarray(u, dtype=np.float64)


def fcm(x: FloatArray, init: FloatArray, m: float, tol: float) -> tuple[FloatArray, FloatArray, float]:
    centres = init.copy()
    u = memberships(x, centres, m)
    for _ in range(100000):
        w = u**m
        new = (w.T @ x) / w.sum(axis=0)[:, None]
        shift = float(np.max(np.linalg.norm(new - centres, axis=1)))
        centres = new
        u = memberships(x, centres, m)
        if shift < tol:
            break
    else:
        raise AssertionError("fuzzy c-means did not converge")
    d2 = np.sum((x[:, None, :] - centres[None, :, :]) ** 2, axis=2)
    return centres, u, float(np.sum(u**m * d2))


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(9)
    scenarios = [
        ("three-blobs-m2", [(0.0, 0.0), (3.5, 0.5), (1.5, 3.5)], 1.1, 15, 2.0),
        ("three-blobs-m1.5", [(0.0, 0.0), (3.5, 0.5), (1.5, 3.5)], 1.1, 15, 1.5),
        ("four-blobs-m3", [(0.0, 0.0), (4.0, 0.0), (0.0, 4.0), (4.0, 4.0)], 1.0, 12, 3.0),
    ]
    for name, centres, spread, size, m in scenarios:
        x = np.concatenate([np.asarray(c) + spread * g.standard_normal((size, 2)) for c in centres])
        init = x[np.arange(len(centres)) * size + 1]
        c, u, objective = fcm(x, init, m, 1e-12)
        hard = np.argmax(u, axis=1).tolist()
        order = list(dict.fromkeys(hard))
        assert len(order) == len(centres), "every cluster should hold some row"
        out.append(
            case(
                name,
                "fuzzy",
                [x, init],
                {
                    "centres": c[order],
                    "memberships": u[:, order],
                    "labels": np.asarray([order.index(label) for label in hard], dtype=np.float64),
                    "objective": np.asarray([objective]),
                },
                rtol=1e-8,
                atol=1e-8,
                m=m,
            )
        )
    return out
