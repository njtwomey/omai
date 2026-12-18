"""The self-organising map against Kohonen's online rule, written out in numpy, and against k-means.

MiniSom and the other Python packages for it are not in the oracle's environment, so the update rule is written out from
the definition: rows are visited one at a time; the best-matching unit is the nearest node (the first in grid order on
a tie); every node moves towards the row by lr h (x - w), with h the Gaussian of its grid distance to the unit,
exp(-g^2 / (2 sigma^2)); and the learning rate and the width shrink by 1 / (1 + t / (epochs / 2)) from epoch to epoch
(the decay of MiniSom's default, applied per epoch). Weights of h below 1e-6 are skipped, as in the library.

The visiting order of an epoch is random, and the result depends on it, so the fixture holds the result for every
order: for each epoch a case lists the new weights of all n! orders in lexicographic order (the order of
itertools.permutations), and the test finds the order its key produced. One epoch from a given state (at two epochs of
the decay), and two epochs in a row from the start (every pair of orders), are covered that way.

The estimator is compared with scikit-learn's k-means on four well-separated blobs on a two by two grid: a map with as
many nodes as clusters must put its prototypes on the cluster centres, up to the movement the last learning rate
leaves. The U-matrix, the mean distance of a node to its grid neighbours, is checked against scipy's pairwise distances.
"""

from importlib.metadata import version
from itertools import permutations
from typing import Any, cast

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

REFERENCE: dict[str, str] = {
    "scikit-learn": version("scikit-learn"),
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}


def epoch(
    x: FloatArray,
    weights: FloatArray,
    grid: tuple[int, int],
    t: int,
    epochs: int,
    rate: float,
    sigma: float,
    order: tuple[int, ...],
) -> FloatArray:
    decay = 1.0 / (1.0 + t / (epochs / 2.0))
    lr = rate * decay
    width = max(sigma * decay, 1e-3)
    cols = grid[1]
    coords = np.array([[u // cols, u % cols] for u in range(grid[0] * grid[1])], dtype=np.float64)
    w = weights.copy()
    for i in order:
        best = int(np.argmin(np.sum((w - x[i]) ** 2, axis=1)))
        gap = np.sum((coords - coords[best]) ** 2, axis=1)
        h = np.exp(-gap / (2.0 * width * width))
        h[h < 1e-6] = 0.0
        w = w + lr * h[:, None] * (x[i] - w)
    return w


def all_orders(
    x: FloatArray, weights: FloatArray, grid: tuple[int, int], t: int, epochs: int, rate: float, sigma: float
) -> FloatArray:
    orders = list(permutations(range(x.shape[0])))
    return np.stack([epoch(x, weights, grid, t, epochs, rate, sigma, o).ravel() for o in orders])


def one_epoch_cases() -> list[Case]:
    g = rng(51)
    x = np.asarray(g.uniform(-1, 1, (5, 2)), dtype=np.float64)
    start = np.asarray(g.uniform(-1, 1, (6, 2)), dtype=np.float64)
    out: list[Case] = []
    for t in (0, 3):
        results = all_orders(x, start, (2, 3), t, 8, 0.5, 1.5)
        out.append(
            case(
                f"epoch/t{t}",
                "epoch",
                [x, start],
                {"weights": results},
                rtol=1e-10,
                atol=1e-12,
                rows=2,
                cols=3,
                epochs=8,
                t=t,
                rate=0.5,
                sigma=1.5,
            )
        )
    return out


def two_epoch_case() -> Case:
    g = rng(52)
    x = np.asarray(g.uniform(-1, 1, (4, 2)), dtype=np.float64)
    start = np.asarray(g.uniform(-1, 1, (4, 2)), dtype=np.float64)
    orders = list(permutations(range(4)))
    rows: list[FloatArray] = []
    for first in orders:
        mid = epoch(x, start, (2, 2), 0, 2, 0.5, 1.0, first)
        for second in orders:
            rows.append(epoch(x, mid, (2, 2), 1, 2, 0.5, 1.0, second).ravel())
    return case(
        "epochs/two",
        "twoEpochs",
        [x, start],
        {"weights": np.stack(rows)},
        rtol=1e-10,
        atol=1e-12,
        rows=2,
        cols=2,
        epochs=2,
        rate=0.5,
        sigma=1.0,
    )


def blobs_case() -> Case:
    g = rng(53)
    centres = np.array([[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]])
    x = np.asarray(np.concatenate([c + 0.3 * g.standard_normal((20, 2)) for c in centres]), dtype=np.float64)
    x = x[g.permutation(x.shape[0])]
    model: Any = cast(Any, KMeans)(n_clusters=4, n_init=10, random_state=0).fit(x)
    centroids = np.asarray(model.cluster_centers_, dtype=np.float64)
    error = float(np.mean(np.min(cdist(x, centroids), axis=1)))
    return case(
        "blobs/kmeans",
        "blobs",
        [x],
        {"centroids": centroids, "error": np.asarray([error])},
        rtol=1e-8,
        atol=1e-8,
        rows=2,
        cols=2,
        epochs=100,
    )


def u_matrix_case() -> Case:
    g = rng(54)
    rows, cols = 3, 4
    w = np.asarray(g.standard_normal((rows * cols, 2)), dtype=np.float64)
    gap = cdist(w, w)
    result = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            near = [
                (r + dr) * cols + (c + dc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            result[r, c] = float(np.mean([gap[r * cols + c, v] for v in near]))
    return case("umatrix", "umatrix", [w], result, rtol=1e-12, atol=1e-12, rows=rows, cols=cols)


def cases() -> list[Case]:
    return [*one_epoch_cases(), two_epoch_case(), blobs_case(), u_matrix_case()]
