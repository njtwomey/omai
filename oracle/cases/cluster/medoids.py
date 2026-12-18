"""k-medoids (PAM and CLARA) against Kaufman and Rousseeuw's algorithm written out in numpy.

scikit-learn has no k-medoids, and `sklearn_extra.cluster.KMedoids` is not part of the oracle's environment. The
reference is PAM as that package (and the book) define it with the BUILD start: the first medoid minimises the total
dissimilarity, each further one lowers it the most; then, until no exchange helps, the single best exchange of a medoid
for a non-medoid is made. The data have no tied dissimilarities and no cluster of fewer than three rows (whose two
medoids would be equally good), so every choice is unique. The result is the set of medoid rows, the medoid row each
row is nearest to, and the total dissimilarity; a brute-force search over every set of k rows gives the optimum, which
no run may beat.

CLARA on a sample that is the whole dataset is PAM, so it has the same reference; on smaller samples it is random, and
only the bound from the optimum is checked.
"""

from itertools import combinations

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def dissimilarities(x: FloatArray, metric: str) -> FloatArray:
    """Pairwise Euclidean or Manhattan distances of the rows."""
    gaps = x[:, None, :] - x[None, :, :]
    if metric == "euclidean":
        return np.asarray(np.sqrt(np.sum(gaps**2, axis=2)), dtype=np.float64)
    return np.asarray(np.sum(np.abs(gaps), axis=2), dtype=np.float64)


def total(d: FloatArray, medoids: list[int]) -> float:
    return float(np.sum(np.min(d[:, medoids], axis=1)))


def pam(d: FloatArray, k: int) -> list[int]:
    n = len(d)
    medoids: list[int] = []
    for _ in range(k):
        candidates = [i for i in range(n) if i not in medoids]
        costs = [total(d, [*medoids, i]) for i in candidates]
        medoids.append(candidates[int(np.argmin(costs))])
    while True:
        current = total(d, medoids)
        best_cost, best = current, None
        for position in range(k):
            for i in range(n):
                if i in medoids:
                    continue
                trial = [*medoids]
                trial[position] = i
                cost = total(d, trial)
                if cost < best_cost - 1e-12:
                    best_cost, best = cost, trial
        if best is None:
            return medoids
        medoids = best


def has_unique_medoids(d: FloatArray, medoids: list[int]) -> bool:
    """Whether every cluster has one best medoid: a cluster of two rows, say, has two equally good ones."""
    nearest = np.argmin(d[:, medoids], axis=1)
    for j in range(len(medoids)):
        members = np.flatnonzero(nearest == j)
        sums = np.sort(d[np.ix_(members, members)].sum(axis=1))
        if len(sums) < 3 or sums[1] - sums[0] < 1e-9:
            return False
    return True


def scattered(k: int, metric: str) -> FloatArray:
    """The first seeded scatter of 24 points whose PAM clusters each have a unique medoid."""
    for seed in range(100, 400):
        x = rng(seed).uniform(0, 10, (24, 2))
        d = dissimilarities(x, metric)
        if has_unique_medoids(d, pam(d, k)):
            return x
    raise AssertionError("no scatter without a tied medoid")


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(18)
    blobs = np.concatenate([g.normal(c, 0.7, (8, 2)) for c in [(0, 0), (6, 1), (2, 6)]])
    for name, x, k, metric in [
        ("blobs/euclidean", blobs, 3, "euclidean"),
        ("scatter/euclidean", scattered(4, "euclidean"), 4, "euclidean"),
        ("scatter/cityblock", scattered(3, "cityblock"), 3, "cityblock"),
    ]:
        d = dissimilarities(x, metric)
        medoids = pam(d, k)
        assert has_unique_medoids(d, medoids)
        optimum = min(total(d, list(c)) for c in combinations(range(len(x)), k))
        cost = total(d, medoids)
        assert cost >= optimum - 1e-9
        expected = {
            "medoids": np.asarray(sorted(medoids), dtype=np.float64),
            "assigned": np.asarray([medoids[j] for j in np.argmin(d[:, medoids], axis=1)], dtype=np.float64),
            "cost": np.asarray([cost]),
        }
        for fn in ("pamAlgorithm", "kMedoidsPam", "kMedoidsClaraAllRows", "claraAlgorithmAllRows"):
            out.append(case(f"{name}/{fn}", fn, [x], expected, rtol=1e-10, atol=1e-10, nClusters=k, metric=metric))
        out.append(
            case(
                f"{name}/clara-bound",
                "claraBound",
                [x],
                {"gap": np.asarray([0.0])},
                rtol=0.0,
                atol=1e-9,
                nClusters=k,
                metric=metric,
                optimum=float(optimum),
                sampleSize=max(k + 2, len(x) // 2),
            )
        )
    return out
