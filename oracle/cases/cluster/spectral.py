"""Spectral clustering against scikit-learn's `SpectralClustering`: the partition of non-convex clusters.

Both build an affinity graph (an RBF kernel, or symmetrised nearest-neighbour connectivity with each row counting
itself among its neighbours), embed the rows by the leading eigenvectors of its normalised Laplacian, and run k-means on
the embedding. They differ in a detail: omai normalises the rows of the embedding to unit length (Ng, Jordan and
Weiss), scikit-learn leaves them. Where the clusters are clearly separated in the graph the two partitions are the
same, which is what is compared (labels renumbered by first appearance). Each dataset is one on which scikit-learn
finds the true clusters, which the oracle asserts, so that the signal is clear.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_blobs, make_circles, make_moons

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}


def spectral(k: int, affinity: str, gamma: float, neighbours: int) -> SpectralClustering:
    """scikit-learn's estimator; its stubs declare these arguments as strings, so they go in through a typed mapping."""
    options: dict[str, Any] = {
        "n_clusters": k,
        "affinity": affinity,
        "gamma": gamma,
        "n_neighbors": neighbours,
        "assign_labels": "kmeans",
        "n_init": 20,
        "random_state": 0,
    }
    return SpectralClustering(**options)


def first_seen(labels: FloatArray) -> FloatArray:
    seen: dict[int, int] = {}
    out = np.empty(len(labels))
    for i, v in enumerate(labels.tolist()):
        seen.setdefault(int(v), len(seen))
        out[i] = seen[int(v)]
    return out


def cases() -> list[Case]:
    out: list[Case] = []
    moons, moons_truth = make_moons(80, noise=0.05, random_state=3)
    circles, circles_truth = make_circles(80, noise=0.03, factor=0.4, random_state=3)
    drawn = make_blobs(n_samples=60, centers=[(0, 0), (6, 0), (3, 5)], cluster_std=0.7, random_state=3)
    blobs, blobs_truth = np.asarray(drawn[0], dtype=np.float64), np.asarray(drawn[1])
    scenarios = [
        ("moons/rbf", moons, moons_truth, 2, "rbf", 20.0, 10),
        ("moons/nearest-neighbours", moons, moons_truth, 2, "nearest_neighbors", 1.0, 6),
        ("circles/nearest-neighbours", circles, circles_truth, 2, "nearest_neighbors", 1.0, 6),
        ("circles/rbf", circles, circles_truth, 2, "rbf", 20.0, 10),
        ("blobs/rbf", blobs, blobs_truth, 3, "rbf", 0.2, 10),
    ]
    for name, x, truth, k, affinity, gamma, neighbours in scenarios:
        sc = spectral(k, affinity, gamma, neighbours).fit(x)
        labels = first_seen(np.asarray(sc.labels_, dtype=np.float64))
        assert np.array_equal(labels, first_seen(np.asarray(truth, dtype=np.float64))), f"{name}: not the truth"
        out.append(
            case(
                name,
                "spectral",
                [x],
                {"labels": labels},
                rtol=0.0,
                atol=0.0,
                nClusters=k,
                affinity=affinity,
                gamma=gamma,
                nNeighbors=neighbours,
            )
        )
    return out
