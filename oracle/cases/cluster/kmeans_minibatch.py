"""Mini-batch k-means against scikit-learn.

scikit-learn draws each batch with replacement from its own generator, omai draws it without replacement from its own
keys, so two runs cannot be compared batch by batch. What both fix is compared.

When every batch is the whole dataset and the initial centres sit one in each of well-separated blobs, the assignment of
the first batch is final, each centre is the running mean (rate 1 / count) of the rows assigned to it, and so it is the
cluster mean after any number of batches: the `KMeans` solution from the same initial centres (centres, labels and
inertia, to rounding).

For a stream of small batches the centres wander around the cluster means by about the spread over the square root of
the rows each has absorbed; `MiniBatchKMeans` and omai both end within that distance of the means, which is the
tolerance.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.cluster import KMeans, MiniBatchKMeans

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}


def blobs(seed: int, sizes: list[int], d: int, spread: float, radius: float) -> tuple[FloatArray, FloatArray]:
    """Well-separated blobs on a circle, and one row from each as initial centres."""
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


def lloyd(k: int, init: FloatArray) -> KMeans:
    """Lloyd's k-means from given centres, run until no row moves; the stubs declare these arguments as strings."""
    options: dict[str, Any] = {
        "n_clusters": k,
        "init": init,
        "n_init": 1,
        "algorithm": "lloyd",
        "tol": 0.0,
        "max_iter": 500,
    }
    return KMeans(**options)


def mini_batch(k: int, init: FloatArray) -> MiniBatchKMeans:
    """Mini-batches of 16 for 60 epochs, with no early stopping and no reassignment of centres."""
    options: dict[str, Any] = {
        "n_clusters": k,
        "init": init,
        "n_init": 1,
        "batch_size": 16,
        "max_iter": 60,
        "max_no_improvement": None,
        "tol": 0.0,
        "reassignment_ratio": 0.0,
        "random_state": 0,
    }
    return MiniBatchKMeans(**options)


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, sizes, d in [("blobs3", 4, [40, 30, 50], 2), ("blobs4", 5, [25, 35, 30, 30], 3)]:
        x, init = blobs(seed, sizes, d, 0.7, 9.0)
        n, k = x.shape[0], len(sizes)
        km = lloyd(k, init).fit(x)
        out.append(
            case(
                f"full-batch/{name}",
                "fullBatch",
                [x, init],
                {
                    "centres": np.asarray(km.cluster_centers_),
                    "labels": np.asarray(km.labels_, dtype=np.float64),
                    "inertia": np.asarray([km.inertia_]),
                },
                rtol=1e-10,
                atol=1e-10,
                batchSize=n,
                steps=6,
            )
        )
        mb = mini_batch(k, init).fit(x)
        # A reference that is itself a random run: the cluster means it approaches are the ones to compare with.
        assert float(np.max(np.abs(mb.cluster_centers_ - km.cluster_centers_))) < 0.2
        out.append(
            case(
                f"stream/{name}",
                "stream",
                [x, init],
                {
                    "centres": np.asarray(mb.cluster_centers_),
                    "labels": np.asarray(mb.labels_, dtype=np.float64),
                },
                rtol=0.0,
                atol=0.2,
                batchSize=16,
                steps=60 * n // 16,
            )
        )
    return out
