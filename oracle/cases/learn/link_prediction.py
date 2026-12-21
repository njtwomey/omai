"""Neighbourhood link-prediction scores against networkx: common neighbours, the Jaccard coefficient, the Adamic-Adar
index, resource allocation and preferential attachment of node pairs of an undirected random graph (some joined by an
edge, most not), given to the estimator as the adjacency matrix."""

import networkx as nx
import numpy as np
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"networkx": nx.__version__}


def cases() -> list[Case]:
    g = nx.gnp_random_graph(14, 0.3, seed=1984)
    adjacency = nx.to_numpy_array(g, nodelist=range(14))
    pairs = [(u, v) for u in range(14) for v in range(u + 1, 14) if (u + 2 * v) % 3 == 0]
    scores: dict[str, list[float]] = {
        "common-neighbours": [float(len(list(nx.common_neighbors(g, u, v)))) for u, v in pairs],
        "jaccard": [float(p) for _, _, p in nx.jaccard_coefficient(g, pairs)],
        "adamic-adar": [float(p) for _, _, p in nx.adamic_adar_index(g, pairs)],
        "resource-allocation": [float(p) for _, _, p in nx.resource_allocation_index(g, pairs)],
        "preferential-attachment": [float(p) for _, _, p in nx.preferential_attachment(g, pairs)],
    }
    return [
        case(
            f"links/{kind}",
            "links",
            [adjacency, np.array(pairs, dtype=np.int64)],
            {"scores": np.array(values)},
            rtol=1e-12,
            atol=1e-12,
            kind=kind,
        )
        for kind, values in scores.items()
    ]
