"""The agglomerative clustering estimator against scikit-learn and scipy: the flat clusters of a cut of the tree.

The `methods/cluster/hierarchical` fixture already compares the linkage matrices with scipy. Here the estimator's
labels, after the tree is cut into a number of clusters or at a height, are compared with `AgglomerativeClustering`
(ward, complete, average, single) and with scipy's `fcluster` for the weighted (WPGMA) linkage, which scikit-learn does
not have. The centroid and median linkages are left out: their trees can invert and a cut then has no single meaning.
Labels are renumbered by first appearance. The height cuts sit between two merge heights, since scikit-learn merges
below the threshold and omai up to it.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering

REFERENCE: dict[str, str] = {
    "scikit-learn": version("scikit-learn"),
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}


def agglomerative(
    n_clusters: int | None, linkage_name: str, threshold: float | None = None, metric: str = "euclidean"
) -> AgglomerativeClustering:
    """scikit-learn's estimator; its stubs declare these arguments as strings, so they go in through a typed mapping."""
    options: dict[str, Any] = {
        "n_clusters": n_clusters,
        "linkage": linkage_name,
        "distance_threshold": threshold,
        "metric": metric,
    }
    return AgglomerativeClustering(**options)


def first_seen(labels: FloatArray) -> FloatArray:
    seen: dict[int, int] = {}
    out = np.empty(len(labels))
    for i, v in enumerate(labels.tolist()):
        seen.setdefault(int(v), len(seen))
        out[i] = seen[int(v)]
    return out


def cases() -> list[Case]:
    g = rng(21)
    x = np.concatenate([g.normal(c, s, (14, 2)) for c, s in [((0, 0), 1.0), ((3, 1), 0.8), ((1, 4), 1.2)]])
    out: list[Case] = []
    for method in ("ward", "complete", "average", "single", "weighted"):
        z = linkage(x, method=method)
        for k in (2, 3, 5):
            scipy_labels = first_seen(np.asarray(fcluster(z, k, criterion="maxclust"), dtype=np.float64))
            if method != "weighted":
                sk = agglomerative(k, method).fit(x)
                sk_labels = first_seen(np.asarray(sk.labels_, dtype=np.float64))
                assert np.array_equal(sk_labels, scipy_labels), f"scikit-learn and scipy differ for {method}, {k}"
            out.append(
                case(
                    f"clusters/{method}/{k}",
                    "cut",
                    [x],
                    {"labels": scipy_labels},
                    rtol=0.0,
                    atol=0.0,
                    linkage=method,
                    nClusters=k,
                )
            )
        heights = z[:, 2]
        threshold = 0.5 * (heights[-6] + heights[-5])
        if method != "weighted":
            sk = agglomerative(None, method, threshold=float(threshold)).fit(x)
            labels = first_seen(np.asarray(sk.labels_, dtype=np.float64))
            assert int(labels.max()) + 1 == 6
            out.append(
                case(
                    f"height/{method}",
                    "cutHeight",
                    [x],
                    {"labels": labels},
                    rtol=0.0,
                    atol=0.0,
                    linkage=method,
                    threshold=float(threshold),
                )
            )
    # Another metric: the Manhattan distance with average linkage.
    sk = agglomerative(3, "average", metric="manhattan").fit(x)
    out.append(
        case(
            "metric/manhattan-average",
            "cutMetric",
            [x],
            {"labels": first_seen(np.asarray(sk.labels_, dtype=np.float64))},
            rtol=0.0,
            atol=0.0,
            nClusters=3,
        )
    )
    return out
