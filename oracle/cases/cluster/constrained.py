"""COP-k-means (Wagstaff et al. 2001) against the algorithm written out from the paper.

scikit-learn has no constrained k-means. The reference here is the paper's pseudo-code in numpy: rows are taken in
order, each goes to the nearest centre that violates no constraint with the rows already placed (a must-link partner
placed in another cluster, or a cannot-link partner placed in this one), the centres become the means, and the two
repeat until no row changes cluster. The constraints are chosen so that the greedy assignment never paints itself into
a corner (the oracle asserts it): omai places such a row where it breaks the fewest constraints, where the paper fails,
and that behaviour has no counterpart here. Each case also asserts that the constraints change the unconstrained
result. Clusters are numbered by the first row that has them, and the centres listed in that order, so that a run from
other initial centres compares.
"""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}

Pairs = list[tuple[int, int]]


def assign(x: FloatArray, centres: FloatArray, must: Pairs, cannot: Pairs) -> list[int]:
    n = len(x)
    labels = [-1] * n
    partners_must: list[list[int]] = [[] for _ in range(n)]
    partners_cannot: list[list[int]] = [[] for _ in range(n)]
    for a, b in must:
        partners_must[a].append(b)
        partners_must[b].append(a)
    for a, b in cannot:
        partners_cannot[a].append(b)
        partners_cannot[b].append(a)
    for i in range(n):
        order = np.argsort(np.sum((centres - x[i]) ** 2, axis=1), kind="stable")
        for c in order.tolist():
            broken = any(labels[j] != -1 and labels[j] != c for j in partners_must[i]) or any(
                labels[j] == c for j in partners_cannot[i]
            )
            if not broken:
                labels[i] = c
                break
        else:
            raise AssertionError(f"row {i} has no feasible cluster")
    return labels


def cop_kmeans(x: FloatArray, init: FloatArray, must: Pairs, cannot: Pairs) -> tuple[FloatArray, list[int], float]:
    centres = init.copy()
    labels = assign(x, centres, must, cannot)
    for _ in range(500):
        means = centres.copy()
        for c in range(len(centres)):
            members = [i for i, label in enumerate(labels) if label == c]
            if members:
                means[c] = x[members].mean(axis=0)
        new = assign(x, means, must, cannot)
        centres = means
        if new == labels:
            break
        labels = new
    else:
        raise AssertionError("COP-k-means did not converge")
    inertia = float(sum(np.sum((x[i] - centres[label]) ** 2) for i, label in enumerate(labels)))
    return centres, labels, inertia


def blobs(seed: int, sizes: list[int], d: int, spread: float, radius: float) -> tuple[FloatArray, FloatArray]:
    g = rng(seed)
    k = len(sizes)
    parts: list[FloatArray] = []
    for i, size in enumerate(sizes):
        angle = 2.0 * np.pi * i / k + 0.3
        centre = np.zeros(d)
        centre[0] = radius * np.cos(angle)
        centre[1] = radius * np.sin(angle)
        parts.append(centre + spread * g.standard_normal((size, d)))
    firsts = np.cumsum([0, *sizes[:-1]])
    x = np.concatenate(parts)
    return x, x[firsts + 1]


def cases() -> list[Case]:
    out: list[Case] = []
    scenarios: list[tuple[str, int, list[int], int, Pairs, Pairs]] = [
        ("three-blobs", 14, [12, 12, 12], 2, [(3, 15), (20, 21)], [(5, 7), (13, 30)]),
        ("four-blobs", 15, [10, 12, 10, 12], 3, [(2, 25), (4, 8), (14, 38)], [(1, 3), (12, 15), (30, 33)]),
    ]
    for name, seed, sizes, d, must, cannot in scenarios:
        x, init = blobs(seed, sizes, d, 0.8, 8.0)
        centres, labels, inertia = cop_kmeans(x, init, must, cannot)
        _, free_labels, _ = cop_kmeans(x, init, [], [])
        assert free_labels != labels, "the constraints should change the result"
        order = list(dict.fromkeys(labels))
        out.append(
            case(
                name,
                "cop",
                [x, init, np.asarray(must, dtype=np.float64), np.asarray(cannot, dtype=np.float64)],
                {
                    "centres": centres[order],
                    "labels": np.asarray([order.index(label) for label in labels], dtype=np.float64),
                    "inertia": np.asarray([inertia]),
                },
                rtol=1e-10,
                atol=1e-10,
            )
        )
    return out
