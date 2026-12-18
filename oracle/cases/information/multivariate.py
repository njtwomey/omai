"""Multivariate information against pyitlib, and partial information decompositions against numpy and scipy.

The total correlation, binding information (dual total correlation), enigmatic information (the O-information) and the
variation of information of count tables against pyitlib on the matching samples. The Williams-Beer and minimum mutual
information decompositions against a numpy restatement, and the BROJA decomposition against a constrained minimisation
by scipy.optimize (SLSQP, restarted, over the distributions that keep the two pairwise marginals).
"""

import importlib.metadata
from typing import Any

import numpy as np
import scipy
import scipy.optimize as so
import scipy.stats as st
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from pyitlib import discrete_random_variable as drv  # pyright: ignore[reportMissingTypeStubs]

NATS: Any = np.e
BITS: Any = 2

REFERENCE: dict[str, str] = {
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "pyitlib": importlib.metadata.version("pyitlib"),
}


def samples_of(counts: FloatArray) -> FloatArray:
    """The samples (one row per variable) whose contingency table is `counts` (non-negative integers)."""
    cells = np.argwhere(np.ones(counts.shape, dtype=bool))
    reps = counts.ravel().astype(np.int64)
    return np.repeat(cells, reps, axis=0).T.astype(np.float64)


def count_table(g: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
    counts = g.integers(0, 6, size=shape).astype(np.float64)
    counts.ravel()[0] = 0.0
    return counts


def entropy_bits(p: FloatArray) -> float:
    return float(st.entropy(p.ravel(), base=2))


def informations(p: FloatArray) -> tuple[float, float, float]:
    """I(S1; T), I(S2; T) and I(S1, S2; T) in bits of a normalised table (source 1, source 2, target)."""
    h_t = entropy_bits(p.sum(axis=(0, 1)))
    first = entropy_bits(p.sum(axis=(1, 2))) + h_t - entropy_bits(p.sum(axis=1))
    second = entropy_bits(p.sum(axis=(0, 2))) + h_t - entropy_bits(p.sum(axis=0))
    joint = entropy_bits(p.sum(axis=2)) + h_t - entropy_bits(p)
    return first, second, joint


def specific(p: FloatArray, source: int) -> FloatArray:
    """The specific information of a source about each target value, in bits."""
    pst = p.sum(axis=1 if source == 0 else 0)
    ps = pst.sum(axis=1, keepdims=True)
    pt = pst.sum(axis=0, keepdims=True)
    safe = np.where(pst > 0, pst, 1.0)
    terms = np.where(pst > 0, pst * np.log2(safe / (ps * pt)), 0.0)
    return np.asarray(terms.sum(axis=0) / pt[0], dtype=np.float64)


def atoms(redundancy: float, p: FloatArray) -> FloatArray:
    first, second, joint = informations(p)
    return np.array([redundancy, first - redundancy, second - redundancy, joint - first - second + redundancy])


def williams_beer(p: FloatArray) -> FloatArray:
    pt = p.sum(axis=(0, 1))
    return atoms(float(np.sum(pt * np.minimum(specific(p, 0), specific(p, 1)))), p)


def minimum_mutual_information(p: FloatArray) -> FloatArray:
    first, second, _ = informations(p)
    return atoms(min(first, second), p)


def conditional_information_nats(q: FloatArray) -> float:
    """I_Q(T; S1 | S2) in nats of a table (source 1, source 2, target)."""
    q12 = q.sum(axis=2, keepdims=True)
    q23 = q.sum(axis=0, keepdims=True)
    q2 = q.sum(axis=(0, 2), keepdims=True)
    safe = np.where(q > 0, q, 1.0)
    ratio = safe * q2 / (np.where(q12 > 0, q12, 1.0) * np.where(q23 > 0, q23, 1.0))
    return float(np.sum(np.where(q > 0, q * np.log(ratio), 0.0)))


def broja_unique(p: FloatArray) -> float:
    """The least I_Q(T; S1 | S2) in bits over the distributions Q with the pairwise marginals of p."""
    n1, n2, nt = p.shape
    p13 = p.sum(axis=1)
    p23 = p.sum(axis=0)
    pt = p.sum(axis=(0, 1))
    start = (p13[:, None, :] * p23[None, :, :]) / pt[None, None, :]
    rows: list[FloatArray] = []
    rhs: list[float] = []
    for s1 in range(n1):
        for t in range(nt):
            a = np.zeros(p.shape)
            a[s1, :, t] = 1.0
            rows.append(a.ravel())
            rhs.append(float(p13[s1, t]))
    for s2 in range(n2 - 1):
        for t in range(nt):
            a = np.zeros(p.shape)
            a[:, s2, t] = 1.0
            rows.append(a.ravel())
            rhs.append(float(p23[s2, t]))
    matrix = np.array(rows)
    target = np.array(rhs)

    def objective(x: FloatArray) -> float:
        return conditional_information_nats(x.reshape(p.shape))

    def gradient(x: FloatArray) -> FloatArray:
        q = x.reshape(p.shape)
        q12 = np.maximum(q.sum(axis=2, keepdims=True), 1e-300)
        return np.asarray(np.log(np.maximum(q, 1e-300) / q12).ravel(), dtype=np.float64)

    constraint = so.LinearConstraint(matrix, target, target)
    bounds = [(0.0, 1.0)] * start.size
    first = so.minimize(
        objective,
        start.ravel(),
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[constraint],
        options={"maxiter": 3000, "ftol": 1e-15},
    )
    second = so.minimize(
        objective,
        first.x,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[constraint],
        options={"maxiter": 3000, "ftol": 1e-16},
    )
    if not second.success or abs(float(np.abs(matrix @ second.x - target).max())) > 1e-9:
        raise RuntimeError("the constrained minimisation did not converge")
    return float(second.fun) / np.log(2)


def broja(p: FloatArray) -> FloatArray:
    first, _, _ = informations(p)
    return atoms(first - broja_unique(p), p)


def cases() -> list[Case]:
    g = rng(700)
    out: list[Case] = []
    tables = {"2": count_table(g, (3, 4)), "3": count_table(g, (2, 3, 3)), "4": count_table(g, (2, 2, 3, 2))}
    for rank, counts in tables.items():
        xs = samples_of(counts)
        for tag, base, kw in [("e", NATS, {}), ("2", BITS, {"base": 2})]:
            out.append(
                case(
                    f"totalCorrelation/rank={rank}/base={tag}",
                    "totalCorrelation",
                    [counts],
                    np.array(drv.information_multi(xs, base=base)),
                    **kw,
                )
            )
            out.append(
                case(
                    f"dualTotalCorrelation/rank={rank}/base={tag}",
                    "dualTotalCorrelation",
                    [counts],
                    np.array(drv.information_binding(xs, base=base)),
                    **kw,
                )
            )
            out.append(
                case(
                    f"oInformation/rank={rank}/base={tag}",
                    "oInformation",
                    [counts],
                    np.array(drv.information_enigmatic(xs, base=base)),
                    **kw,
                )
            )
    two = tables["2"]
    xy = samples_of(two)
    variation = drv.information_variation(xy[0], xy[1], base=NATS)
    both = drv.entropy_joint(xy, base=NATS)
    out.append(case("variationOfInformation", "variationOfInformation", [two], np.array(variation)))
    out.append(
        case("variationOfInformation/base=2", "variationOfInformation", [two], np.array(variation / np.log(2)), base=2)
    )
    out.append(
        case(
            "variationOfInformation/normalised",
            "variationOfInformation",
            [two],
            np.array(variation / both),
            normalised=True,
        )
    )

    for shape in [(2, 2, 2), (3, 2, 2), (2, 3, 3), (3, 3, 2), (2, 2, 4)]:
        name = "x".join(str(n) for n in shape)
        p = g.dirichlet(np.ones(int(np.prod(shape)))).reshape(shape)
        out.append(
            case(
                f"specificInformation/{name}",
                "specificInformation",
                [p],
                np.stack([specific(p, 0), specific(p, 1)]),
            )
        )
        out.append(
            case(
                f"partialInformation/williamsBeer/{name}",
                "partialInformation",
                [p],
                williams_beer(p),
                measure="williamsBeer",
            )
        )
        out.append(
            case(
                f"partialInformation/mmi/{name}",
                "partialInformation",
                [p],
                minimum_mutual_information(p),
                measure="mmi",
            )
        )
        out.append(
            case(
                f"partialInformation/broja/{name}",
                "partialInformation",
                [p],
                broja(p),
                rtol=1e-4,
                atol=2e-5,
                measure="broja",
            )
        )
    return out
