"""The xi extraction of OPTICS against scikit-learn: the clusters `cluster_optics_xi` reads from the orderings of
`compute_optics_graph`, over blobs of unlike densities with a scattered background. The plot itself is the input:
scikit-learn's distances carry rounding noise of a few units in the last place, which would decide ties between equal
reachabilities differently from an ordering computed elsewhere."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.cluster import cluster_optics_xi, compute_optics_graph

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def _data(seed: int) -> FloatArray:
    g = rng(seed)
    centres = g.uniform(-10.0, 10.0, size=(4, 2))
    widths = [0.2, 0.6, 1.2, 0.4]
    parts = [c + w * g.normal(size=(25, 2)) for c, w in zip(centres, widths, strict=True)]
    parts.append(g.uniform(-12.0, 12.0, size=(20, 2)))
    return np.asarray(g.permutation(np.concatenate(parts)), dtype=np.float64)


def cases() -> list[Case]:
    out: list[Case] = []
    settings: list[tuple[int, float, int, bool]] = [
        (5, 0.01, 5, True),
        (5, 0.05, 5, True),
        (5, 0.05, 5, False),
        (8, 0.1, 15, True),
        (10, 0.05, 10, True),
        (5, 0.3, 5, True),
    ]
    for seed in [1, 2, 3]:
        x = _data(seed)
        for min_samples, xi, min_cluster_size, correction in settings:
            ordering, _, reachability, predecessor = compute_optics_graph(
                x,
                min_samples=min_samples,
                max_eps=np.inf,
                metric="euclidean",
                p=2,
                metric_params=None,
                algorithm="brute",
                leaf_size=30,
                n_jobs=None,
            )
            labels, clusters = cluster_optics_xi(
                reachability=reachability,
                predecessor=predecessor,
                ordering=ordering,
                min_samples=min_samples,
                min_cluster_size=min_cluster_size,
                xi=xi,
                predecessor_correction=correction,
            )
            out.append(
                case(
                    f"seed{seed}/{min_samples}-{xi:g}-{min_cluster_size}-{correction}",
                    "xi",
                    [np.where(np.isfinite(reachability), reachability, -1.0), ordering, predecessor],
                    {"labels": labels, "clusters": np.asarray(clusters).reshape(-1)},
                    rtol=1e-12,
                    atol=1e-12,
                    min_samples=min_samples,
                    xi=xi,
                    min_cluster_size=min_cluster_size,
                    correction=correction,
                )
            )
    return out
