"""The popularity and item-based nearest-neighbour recommenders against their definitions in numpy: the item counts of
the log, and the shrunk cosine similarity of the columns of the user by item matrix, each item keeping its k most
similar items (ties to the lower index), a user's score for an item being the summed similarity of the items they took
that keep it as a neighbour."""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def taken_matrix(g: np.random.Generator, users: int, items: int, rate: float) -> FloatArray:
    """A binary user by item matrix in which every user and every item has at least one entry."""
    x = (g.uniform(size=(users, items)) < rate).astype(np.float64)
    for item in range(items):
        x[item % users, item] = 1.0
    for user in range(users):
        x[user, user % items] = 1.0
    return x


def rows_of(x: FloatArray) -> FloatArray:
    """The rows [user, item] of the ones of a matrix."""
    users, items = np.nonzero(x)
    return np.stack([users, items], axis=1).astype(np.float64)


def neighbours(columns: FloatArray, k: int, shrinkage: float) -> tuple[FloatArray, FloatArray]:
    """The k most similar columns of each column: shrunk cosine c / (c + shrinkage), ties to the lower index."""
    count = columns.shape[1]
    shared = columns.T @ columns
    norms = np.sum(columns * columns, axis=0)
    near = np.zeros((count, k))
    alike = np.zeros((count, k))
    for a in range(count):
        scored: list[tuple[float, int]] = []
        for b in range(count):
            if b == a or shared[a, b] == 0:
                continue
            c = shared[a, b]
            s = (c / np.sqrt(norms[a] * norms[b])) * (c / (c + shrinkage))
            scored.append((float(s), b))
        scored.sort(key=lambda t: (-t[0], t[1]))
        for place, (s, b) in enumerate(scored[:k]):
            near[a, place] = b
            alike[a, place] = s
    return near, alike


def cases() -> list[Case]:
    g = rng(1998)
    out: list[Case] = []
    x = taken_matrix(g, 25, 14, 0.25)
    rows = rows_of(x)
    out.append(case("popularity", "popularity", [rows], {"counts": x.sum(axis=0)}, rtol=1e-12, atol=1e-12))
    for k, shrinkage in [(3, 0.0), (6, 2.0), (13, 10.0)]:
        near, alike = neighbours(x, k, shrinkage)
        scores = np.zeros(x.shape)
        for user in range(x.shape[0]):
            for item in np.nonzero(x[user])[0]:
                for place in range(k):
                    scores[user, int(near[item, place])] += alike[item, place]
        out.append(
            case(
                f"item-knn/{k}/{shrinkage:g}",
                "itemKnn",
                [rows],
                {"similarities": alike, "scores": scores},
                rtol=1e-10,
                atol=1e-11,
                k=k,
                shrinkage=shrinkage,
            )
        )
    return out
