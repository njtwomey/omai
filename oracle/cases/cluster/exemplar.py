"""The affinity propagation estimator against scikit-learn: exemplars and labels over damping and preference.

`methods/cluster/exemplar` compares the `affinityPropagationFit` function on one dataset with the default damping.
This fixture runs the estimator, with its damping and preference as hyperparameters, on other datasets: separated blobs
with a median preference, a fixed one, and heavier damping, which both implementations take to the same fixed point.
"""

from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.cluster import AffinityPropagation

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}


def propagation(damping: float, preference: float | None) -> AffinityPropagation:
    """scikit-learn's estimator, with a seed for the tiny noise it adds to the similarities."""
    options: dict[str, Any] = {
        "damping": damping,
        "preference": preference,
        "max_iter": 400,
        "convergence_iter": 20,
        "random_state": 0,
    }
    return AffinityPropagation(**options)


def cases() -> list[Case]:
    g = rng(52)
    out: list[Case] = []
    blobs = np.concatenate([g.normal(c, 0.6, (10, 2)) for c in [(0, 0), (6, 1), (2, 7), (8, 8)]])
    wide = np.concatenate([g.normal(c, 1.0, (14, 2)) for c in [(0, 0), (5, 5)]])
    for name, x, damping, preference in [
        ("blobs/median", blobs, 0.5, None),
        ("blobs/damped", blobs, 0.8, None),
        ("blobs/fixed", blobs, 0.7, -40.0),
        ("pair/median", wide, 0.6, None),
        ("pair/fixed", wide, 0.9, -60.0),
    ]:
        ap = propagation(damping, preference).fit(x)
        params = {"damping": damping, **({} if preference is None else {"preference": preference})}
        out.append(
            case(
                f"{name}/centres",
                "centres",
                [x],
                np.asarray(ap.cluster_centers_indices_, dtype=np.float64),
                **params,
            )
        )
        out.append(case(f"{name}/labels", "labels", [x], np.asarray(ap.labels_, dtype=np.float64), **params))
    return out
