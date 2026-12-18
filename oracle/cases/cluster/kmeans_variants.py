"""k-means variants against scikit-learn: bisecting, Elkan and kernel k-means.

Bisecting and Elkan k-means start from a random draw of omai's own, so a run is compared by what it must reach on
well-separated blobs: the same partition (labels renumbered by first appearance), the same centres (listed in that
order) and the same inertia as `BisectingKMeans` and `KMeans(algorithm='elkan')`.

Kernel k-means is Lloyd's algorithm in the feature space of a kernel. Written through an exact factorisation of the Gram
matrix (`K = F F^T` from its eigendecomposition), it is `KMeans` on the rows of `F`: with the same initial labels
the two make the same reassignments, and the final labels and objective (the feature-space inertia) are compared. The
estimator is compared on two concentric rings, two moons and two nested circles, which no input-space k-means separates,
against the best of fifty restarts of `KMeans` on `F`.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics.pairwise import rbf_kernel

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}


def blobs(seed: int, sizes: list[int], d: int, spread: float, radius: float) -> FloatArray:
    """Well-separated blobs of the given sizes, their centres on a circle of the given radius."""
    g = rng(seed)
    k = len(sizes)
    parts: list[FloatArray] = []
    for i, size in enumerate(sizes):
        angle = 2.0 * np.pi * i / k + 0.3
        centre = np.zeros(d)
        centre[0] = radius * np.cos(angle)
        centre[1] = radius * np.sin(angle)
        parts.append(centre + spread * g.standard_normal((size, d)))
    return np.concatenate(parts)


def first_seen(labels: FloatArray) -> tuple[FloatArray, list[int]]:
    """Labels renumbered by first appearance, and the old label of each new one."""
    order: list[int] = []
    out = np.empty(len(labels))
    for i, v in enumerate(labels.tolist()):
        if int(v) not in order:
            order.append(int(v))
        out[i] = order.index(int(v))
    return out, order


def features(gram: FloatArray) -> FloatArray:
    """An exact factorisation `F F^T = K` of a Gram matrix."""
    w, v = np.linalg.eigh(gram)
    return np.asarray(v * np.sqrt(np.clip(w, 0.0, None)), dtype=np.float64)


def bisecting(k: int, strategy: str) -> BisectingKMeans:
    """Bisecting k-means with five starts per split; the stubs declare these arguments as strings."""
    options: dict[str, Any] = {
        "n_clusters": k,
        "bisecting_strategy": strategy,
        "n_init": 5,
        "random_state": 0,
        "tol": 1e-10,
        "max_iter": 500,
    }
    return BisectingKMeans(**options)


def lloyd(k: int, init: FloatArray | str, n_init: int, algorithm: str, tol: float) -> KMeans:
    """k-means with the given initial centres (or a seeding rule) and restarts; the stubs declare these as strings."""
    options: dict[str, Any] = {
        "n_clusters": k,
        "init": init,
        "n_init": n_init,
        "algorithm": algorithm,
        "tol": tol,
        "max_iter": 1000,
        "random_state": 0,
    }
    return KMeans(**options)


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, sizes, d in [("blobs3", 1, [30, 20, 25], 2), ("blobs4", 2, [18, 22, 16, 24], 3)]:
        x = blobs(seed, sizes, d, 0.7, 9.0)
        k = len(sizes)
        for strategy in ("biggest_inertia", "largest_cluster"):
            km = bisecting(k, strategy).fit(x)
            labels, order = first_seen(np.asarray(km.labels_, dtype=np.float64))
            out.append(
                case(
                    f"bisecting/{name}/{strategy}",
                    "bisecting",
                    [x],
                    {
                        "labels": labels,
                        "centres": np.asarray(km.cluster_centers_)[order],
                        "inertia": np.asarray([km.inertia_]),
                    },
                    rtol=1e-9,
                    atol=1e-9,
                    nClusters=k,
                    strategy=strategy,
                )
            )
        el = lloyd(k, "k-means++", 10, "elkan", 1e-12).fit(x)
        labels, order = first_seen(np.asarray(el.labels_, dtype=np.float64))
        out.append(
            case(
                f"elkan/{name}",
                "elkan",
                [x],
                {
                    "labels": labels,
                    "centres": np.asarray(el.cluster_centers_)[order],
                    "inertia": np.asarray([el.inertia_]),
                },
                rtol=1e-9,
                atol=1e-9,
                nClusters=k,
            )
        )
    # Kernel k-means from given labels: the same reassignments as KMeans on an exact feature map.
    g = rng(31)
    for name, n, k, gamma in [("two-clusters", 24, 2, 0.4), ("three-clusters", 30, 3, 0.25)]:
        x = np.concatenate(
            [g.normal(c, 0.8, (n // k, 2)) for c in np.linspace(0, 5 * (k - 1), k)[:, None] * [[1.0, 0.4]]]
        )
        gram = rbf_kernel(x, gamma=gamma)
        f = features(gram)
        initial = np.asarray(g.integers(0, k, n), dtype=np.int64)
        initial[:k] = np.arange(k)
        centres = np.stack([f[initial == c].mean(axis=0) for c in range(k)])
        km = lloyd(k, centres, 1, "lloyd", 0.0).fit(f)
        out.append(
            case(
                f"kernel-algorithm/{name}",
                "kernelAlgorithm",
                [gram, np.asarray(initial, dtype=np.float64)],
                {"labels": np.asarray(km.labels_, dtype=np.float64), "objective": np.asarray([km.inertia_])},
                rtol=1e-8,
                atol=1e-8,
                nClusters=k,
            )
        )
    # The estimator against the best of fifty restarts of KMeans on the feature map. Kernel k-means is a local search
    # and the optimum on rings needs restarts (omai seeds in the input space, so it takes fifty too).
    gr = rng(31)
    angle = gr.uniform(0, 2 * np.pi, 60)
    radius = np.where(np.arange(60) < 30, 1.0, 4.0) + 0.08 * gr.standard_normal(60)
    rings = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    moons, _ = make_moons(60, noise=0.06, random_state=0)
    circles, _ = make_circles(60, noise=0.04, factor=0.35, random_state=0)
    for name, points, gamma in [("rings", rings, 0.4), ("moons", moons, 1.0), ("circles", circles, 5.0)]:
        f = features(rbf_kernel(points, gamma=gamma))
        best = lloyd(2, "k-means++", 50, "lloyd", 1e-12).fit(f)
        labels, _ = first_seen(np.asarray(best.labels_, dtype=np.float64))
        out.append(
            case(
                f"kernel-estimator/{name}",
                "kernelEstimator",
                [points],
                {"labels": labels, "objective": np.asarray([best.inertia_])},
                rtol=1e-8,
                atol=1e-8,
                nClusters=2,
                gamma=gamma,
                nInit=50,
            )
        )
    return out
