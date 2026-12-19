"""The HDBSCAN estimators against scikit-learn's `HDBSCAN`: labels and membership strengths.

`methods/cluster/density` compares the `hdbscan` function with one setting. This fixture runs the estimators over the
settings that change the tree and its cut: the smallest cluster, the number of core neighbours, the selection rule
(excess of mass or leaves) and the distance scaling alpha, on blobs with noise and on two moons. Labels are renumbered
by first appearance (noise stays -1) and the probabilities are the strengths of membership.

The strengths of the rows of a selected cluster with sub-clusters below it are clipped at the cluster's death (the
largest lambda among its own children), and a lone root selected under `allow_single_cluster` keeps only the rows at
least as deep as its deepest child: both as scikit-learn does, and both cases are here (the moons under excess of mass
have sub-clusters; the single Gaussian has one cluster). One thing is left out: the leaf selection on the moons, where
one row (31) merges at a height another merge ties with (22 tied heights in its single-linkage tree), so which leaf it
falls into depends on the order the tied minimum spanning tree edges are taken in; scikit-learn takes them in the order
of numpy's unstable argsort over Prim's tree, which is not a convention to share, and omai in index order. Also left
out: leaf selection with `allow_single_cluster` on a tree whose only cluster is the root, where scikit-learn marks the
root selected and then keeps only the (empty) set of leaves, so every row is noise; omai takes the root as the one
leaf.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_moons

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}


def hdbscan(size: int, samples: int | None, selection: str, alpha: float, single_ok: bool) -> HDBSCAN:
    """scikit-learn's estimator; its stubs declare these arguments as strings, so they go in through a typed mapping."""
    options: dict[str, Any] = {
        "min_cluster_size": size,
        "min_samples": samples,
        "cluster_selection_method": selection,
        "alpha": alpha,
        "allow_single_cluster": single_ok,
        "copy": True,
    }
    return HDBSCAN(**options)


def first_seen(labels: FloatArray) -> FloatArray:
    seen: dict[int, int] = {}
    out = np.empty(len(labels))
    for i, v in enumerate(labels.tolist()):
        if v < 0:
            out[i] = -1.0
            continue
        seen.setdefault(int(v), len(seen))
        out[i] = seen[int(v)]
    return out


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(11)
    blobs = np.concatenate([g.normal(0, 0.4, (30, 2)), g.normal(3, 0.6, (35, 2)), g.uniform(-2, 5, (8, 2))])
    moons, _ = make_moons(150, noise=0.07, random_state=4)
    single = rng(12).normal(0, 1, (40, 2))
    scenarios = [
        ("blobs/default", blobs, 5, None, "eom", 1.0, False, True),
        ("blobs/leaf", blobs, 5, None, "leaf", 1.0, False, True),
        ("blobs/min-samples-3", blobs, 8, 3, "eom", 1.0, False, True),
        ("blobs/alpha", blobs, 10, None, "eom", 1.5, False, True),
        ("blobs/leaf-min-samples-5", blobs, 5, 5, "leaf", 0.8, False, True),
        ("moons/eom", moons, 10, None, "eom", 1.0, False, True),
        ("single/eom", single, 5, None, "eom", 1.0, True, True),
    ]
    for name, x, size, samples, selection, alpha, single_ok, strengths in scenarios:
        h = hdbscan(size, samples, selection, alpha, single_ok).fit(x)
        out.append(
            case(
                name,
                "hdbscan",
                [x],
                {
                    "labels": first_seen(np.asarray(h.labels_, dtype=np.float64)),
                    **({"probabilities": np.asarray(h.probabilities_, dtype=np.float64)} if strengths else {}),
                },
                rtol=1e-8,
                atol=1e-8,
                minClusterSize=size,
                minSamples=samples if samples is not None else -1,
                selection=selection,
                alpha=alpha,
                allowSingleCluster=1 if single_ok else 0,
            )
        )
    return out
