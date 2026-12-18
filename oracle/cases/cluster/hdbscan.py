"""The HDBSCAN estimators against scikit-learn's `HDBSCAN`: labels and membership strengths.

`methods/cluster/density` compares the `hdbscan` function with one setting. This fixture runs the estimators over the
settings that change the tree and its cut: the smallest cluster, the number of core neighbours, the selection rule
(excess of mass or leaves) and the distance scaling alpha, on blobs with noise and on two moons. Labels are renumbered
by first appearance (noise stays -1) and the probabilities are the strengths of membership.

The blobs have no sub-structure inside a selected cluster, and omai and scikit-learn agree on labels and strengths there
to rounding. Three things differ and are left out of this fixture, because they are not conventions the two share: the
strengths of the rows of a selected cluster that has sub-clusters below it (scikit-learn clips them at the largest
lambda of the cluster's own children, so most are 1; omai gives fractions), the leaf selection on the moons, and the
rows that `allow_single_cluster` labels (scikit-learn keeps only the densest, omai labels every row). The moons are
kept for their labels under excess of mass, which agree.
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
    scenarios = [
        ("blobs/default", blobs, 5, None, "eom", 1.0, False, True),
        ("blobs/leaf", blobs, 5, None, "leaf", 1.0, False, True),
        ("blobs/min-samples-3", blobs, 8, 3, "eom", 1.0, False, True),
        ("blobs/alpha", blobs, 10, None, "eom", 1.5, False, True),
        ("blobs/leaf-min-samples-5", blobs, 5, 5, "leaf", 0.8, False, True),
        ("moons/eom-labels", moons, 10, None, "eom", 1.0, False, False),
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
