"""Path search over an explicit weighted digraph (search/problem.ts's graphProblem) against NetworkX.

Random directed graphs with weights in [0.5, 5] (parallel edges keep the smallest weight, as graphProblem does). For
each target reachable from node 0, NetworkX's Dijkstra gives the least cost, which uniform-cost search, A* with a zero
heuristic, IDA* and recursive best-first search must reach, and its breadth-first search gives the fewest edges, which
breadth-first and bidirectional search must reach."""

import networkx as nx
import numpy as np
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"networkx": nx.__version__, "numpy": np.__version__}


def digraph(seed: int, n: int, m: int) -> list[list[float]]:
    """`m` random edges `[u, v, w]` on `n` nodes without self-loops, the smallest weight of parallel edges kept."""
    rng = np.random.default_rng(seed)
    best: dict[tuple[int, int], float] = {}
    for _ in range(m):
        u, v = (int(x) for x in rng.integers(0, n, 2))
        if u == v:
            continue
        w = float(np.round(rng.uniform(0.5, 5.0), 3))
        best[(u, v)] = min(w, best.get((u, v), w))
    return [[u, v, w] for (u, v), w in best.items()]


def cases() -> list[Case]:
    out: list[Case] = []
    for seed, n, m in [(1, 40, 110), (2, 25, 90), (3, 60, 150)]:
        edges = digraph(seed, n, m)
        g: nx.DiGraph[int] = nx.DiGraph()
        g.add_nodes_from(range(n))
        for u, v, w in edges:
            g.add_edge(int(u), int(v), weight=w)
        cost = nx.single_source_dijkstra_path_length(g, 0)
        hops = nx.single_source_shortest_path_length(g, 0)
        targets = sorted(t for t in cost if t != 0)
        out.append(
            case(
                f"digraph/seed={seed}/n={n}",
                "paths",
                [],
                {
                    "cost": np.asarray([cost[t] for t in targets], dtype=np.float64),
                    "hops": np.asarray([hops[t] for t in targets], dtype=np.float64),
                },
                rtol=1e-12,
                atol=1e-12,
                n=n,
                edges=edges,
                targets=targets,
                unreachable=[t for t in range(n) if t not in cost],
            )
        )
    return out
