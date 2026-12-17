"""Shortest paths among rectangular obstacles, exactly: the visibility graph of the start, the goal and the rectangle
corners, searched with NetworkX. A shortest path turns only at corners, so this is the optimum that the sampling
planners (RRT, RRT*, PRM) and any-angle grid search (Theta*) are measured against. Each rectangle is grown by 1e-9,
which closes the seam between two that share an edge, so the lengths are the optimum to about that much."""

import math

import networkx as nx
import numpy as np
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"networkx": nx.__version__}

type Point = tuple[float, float]
type Rectangle = tuple[float, float, float, float]
"""x, y, width and height."""

SIDE = 100.0
GROWTH = 1e-9


def crosses(a: Point, b: Point, box: Rectangle) -> bool:
    """Whether the segment from a to b passes through the open interior of a rectangle (Liang and Barsky's clip)."""
    x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    dx, dy = b[0] - a[0], b[1] - a[1]
    low, high = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0.0:
            if q <= 0.0:
                return False
            continue
        t = q / p
        if p < 0.0:
            low = max(low, t)
        else:
            high = min(high, t)
    if high - low <= 1e-12:
        return False
    mid = (low + high) / 2
    x, y = a[0] + mid * dx, a[1] + mid * dy
    return x0 + 1e-12 < x < x1 - 1e-12 and y0 + 1e-12 < y < y1 - 1e-12


def shortest(boxes: list[Rectangle], start: Point, goal: Point, growth: float = GROWTH) -> float | None:
    """The length of the shortest path from start to goal inside the square that enters no rectangle grown by
    `growth` on every side, or None."""
    grown = [(x - growth, y - growth, w + 2 * growth, h + 2 * growth) for x, y, w, h in boxes]
    nodes: list[Point] = [start, goal]
    for x, y, w, h in grown:
        nodes.extend((cx, cy) for cx in (x, x + w) for cy in (y, y + h) if 0 <= cx <= SIDE and 0 <= cy <= SIDE)
    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            if not any(crosses(a, b, box) for box in grown):
                graph.add_edge(i, j, weight=math.dist(a, b))
    if not nx.has_path(graph, 0, 1):
        return None
    return float(nx.dijkstra_path_length(graph, 0, 1))


def inside(point: Point, box: Rectangle, margin: float) -> bool:
    """Whether a point is within a margin of a rectangle."""
    x, y, w, h = box
    return x - margin <= point[0] <= x + w + margin and y - margin <= point[1] <= y + h + margin


NAMED: dict[str, tuple[list[Rectangle], Point, Point]] = {
    "gap": ([(47, 0, 6, 70), (47, 82, 6, 18)], (10, 50), (90, 50)),
    "passage": ([(40, 0, 20, 47), (40, 53, 20, 47)], (10, 20), (90, 80)),
    "trap": ([(20, 26, 36, 4), (20, 70, 36, 4), (52, 30, 4, 40)], (36, 50), (90, 50)),
}


def rounded(value: float) -> float:
    """A coordinate on a tenth, so that the fixture reads and both sides hold the same number."""
    return round(value, 1)


def cases() -> list[Case]:
    out: list[Case] = []
    instances = dict(NAMED)
    rng = np.random.default_rng(1)
    start, goal = (3.0, 50.0), (97.0, 50.0)
    while len(instances) < len(NAMED) + 8:
        boxes: list[Rectangle] = [
            (
                rounded(rng.uniform(10, 80)),
                rounded(rng.uniform(0, 80)),
                rounded(rng.uniform(4, 20)),
                rounded(rng.uniform(8, 36)),
            )
            for _ in range(10)
        ]
        if any(inside(start, b, 2) or inside(goal, b, 2) for b in boxes):
            continue
        length = shortest(boxes, start, goal)
        # Keep the ones with a way through that is not the straight line and does not hang on a gap narrower than 2:
        # a grid or a sample budget of this size is not expected to find such a gap.
        clear = shortest(boxes, start, goal, growth=1.0)
        if length is not None and clear is not None and length > 96 and clear < 1.05 * length:
            instances[f"random{len(instances) - len(NAMED)}"] = (boxes, start, goal)
    for name, (boxes, a, b) in instances.items():
        length = shortest(boxes, a, b)
        assert length is not None
        out.append(
            case(
                name,
                "shortestPath",
                [],
                np.array(length),
                width=SIDE,
                height=SIDE,
                obstacles=[[float(v) for v in box] for box in boxes],
                start=[float(a[0]), float(a[1])],
                goal=[float(b[0]), float(b[1])],
                rtol=1e-6,
                atol=1e-6,
            )
        )
    return out
