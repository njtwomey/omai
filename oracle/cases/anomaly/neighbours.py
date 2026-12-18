"""The connectivity-based outlier factor and the k-nearest-neighbour distance detector (anomaly/neighbours.ts).

The local outlier factor has its scikit-learn reference in lof.py; these two have none installed (pyod is not), so the
neighbour search is scikit-learn's `NearestNeighbors` and the scores are written out from the definitions.

The connectivity-based outlier factor (Tang, Chen, Fu and Cheung 2002): the set-based nearest path of a point p
through its k nearest neighbours starts at p and repeatedly adds the neighbour closest to any point already on the
path, with edge costs c_1 .. c_k; the average chaining distance is ac(p) = sum_i 2 (k + 1 - i) / (k (k + 1)) c_i, and
the factor is ac(p) divided by the mean of ac over the neighbours of p. A training row leaves itself out of its
neighbourhood; a new row takes its k nearest training rows and their training values of ac.

The k-nearest-neighbour distance score (Ramaswamy et al. 2000; Angiulli and Pizzuti 2002): the distance to the k-th
nearest other row, or the mean or median of the k nearest distances. The threshold flags the contamination fraction of
the training rows (the 1 - contamination quantile of their scores, numpy's linear interpolation) and the decision
function is the threshold minus the score."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn import __version__ as sklearn_version
from sklearn.neighbors import NearestNeighbors

REFERENCE: dict[str, str] = {"scikit-learn": sklearn_version, "numpy": np.__version__}

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]

TOL = {"rtol": 1e-9, "atol": 1e-10}


def chaining_distance(group: Matrix, metric: str) -> float:
    """The average chaining distance of the first row of `group` through the others (the set-based nearest path)."""
    gaps = group[:, None, :] - group[None, :, :]
    distances = np.abs(gaps).sum(axis=2) if metric == "manhattan" else np.sqrt((gaps**2).sum(axis=2))
    k = len(group) - 1
    path = [0]
    remaining = list(range(1, k + 1))
    total = 0.0
    for step in range(1, k + 1):
        cost = distances[np.ix_(path, remaining)].min(axis=0)
        at = int(np.argmin(cost))
        total += 2.0 * (k + 1 - step) / (k * (k + 1)) * float(cost[at])
        path.append(remaining.pop(at))
    return total


def cof(train: Matrix, query: Matrix, k: int, metric: str) -> tuple[Vector, Vector]:
    """The factors of the training rows (each out of its own neighbourhood) and of the new rows."""
    search = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(train)
    _, within = search.kneighbors(train)
    ac_train = np.array([chaining_distance(train[np.r_[i, within[i, 1:]]], metric) for i in range(len(train))])
    training = np.array([ac_train[i] / ac_train[within[i, 1:]].mean() for i in range(len(train))])
    _, near = NearestNeighbors(n_neighbors=k, metric=metric).fit(train).kneighbors(query)
    novel = np.array(
        [
            chaining_distance(np.vstack([query[i], train[near[i]]]), metric) / ac_train[near[i]].mean()
            for i in range(len(query))
        ]
    )
    return training, novel


def aggregate(distances: Matrix, how: str) -> Vector:
    if how == "largest":
        return np.asarray(distances[:, -1])
    if how == "mean":
        return np.asarray(distances.mean(axis=1))
    return np.asarray(np.median(distances, axis=1))


def cases() -> list[Case]:
    g = rng(2002)
    x = np.concatenate([g.normal(0, 1, (40, 2)), g.uniform(-6, 6, (5, 2))])
    q = g.uniform(-4, 4, (6, 2))
    out: list[Case] = []
    for metric in ["euclidean", "manhattan"]:
        for k in [3, 8]:
            training, novel = cof(x, q, k, metric)
            out.append(
                case(
                    f"cof/{metric}/k{k}",
                    "cof",
                    [x, q],
                    {"scores": training, "novel": novel},
                    **TOL,
                    k=k,
                    metric=metric,
                )
            )
    for how in ["largest", "mean", "median"]:
        for k in [1, 5, 12]:
            search = NearestNeighbors(n_neighbors=k + 1).fit(x)
            training = aggregate(search.kneighbors(x)[0][:, 1:], how)
            novel = aggregate(NearestNeighbors(n_neighbors=k).fit(x).kneighbors(q)[0], how)
            threshold = float(np.quantile(training, 0.85))
            out.append(
                case(
                    f"knn/{how}/k{k}",
                    "knn",
                    [x, q],
                    {
                        "scores": training,
                        "novel": novel,
                        "decision": threshold - novel,
                        "predict": np.where(novel > threshold, -1.0, 1.0),
                        "threshold": np.asarray(threshold),
                    },
                    **TOL,
                    k=k,
                    aggregation=how,
                    contamination=0.15,
                )
            )
    return out
