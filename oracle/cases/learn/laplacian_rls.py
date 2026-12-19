"""Laplacian-regularised least squares (Belkin, Niyogi and Sindhwani 2006) against its closed form: the symmetric
k-nearest-neighbour graph of scikit-learn's `NearestNeighbors` with heat-kernel weights, its Laplacian from
`scipy.sparse.csgraph.laplacian` (plain or normalised), the kernel of scikit-learn's `rbf_kernel`, and the system
`(J K + gammaA l I + gammaI l / n^2 L K) alpha = Y` solved by `numpy.linalg.solve`. The values of the expansion at
held rows are compared."""

import numpy as np
import scipy
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.sparse.csgraph import laplacian
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import NearestNeighbors

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def graph_laplacian(x: FloatArray, neighbours: int, graph_gamma: float, normalised: bool) -> FloatArray:
    """The Laplacian of the symmetric kNN graph with weights exp(-graph_gamma |x - y|^2)."""
    n = len(x)
    _, idx = NearestNeighbors(n_neighbors=min(neighbours + 1, n)).fit(x).kneighbors(x)
    w = np.zeros((n, n))
    for i in range(n):
        for j in idx[i]:
            if j == i:
                continue
            v = np.exp(-graph_gamma * np.sum((x[i] - x[j]) ** 2))
            w[i, j] = v
            w[j, i] = v
    return np.asarray(laplacian(w, normed=normalised), dtype=np.float64)


def decision(
    x: FloatArray,
    targets: FloatArray,
    labelled: FloatArray,
    held: FloatArray,
    gamma: float,
    gamma_a: float,
    gamma_i: float,
    neighbours: int,
    graph_gamma: float,
    normalised: bool,
) -> FloatArray:
    """The expansion's values at the held rows: targets [n, outputs], zero on the unlabelled rows."""
    n = len(x)
    nl = int(labelled.sum())
    k = rbf_kernel(x, x, gamma=gamma)
    lap = graph_laplacian(x, neighbours, graph_gamma, normalised)
    a = labelled[:, None] * k + gamma_a * nl * np.eye(n) + (gamma_i * nl / n**2) * (lap @ k)
    alpha = np.linalg.solve(a, targets)
    return rbf_kernel(held, x, gamma=gamma) @ alpha


def cases() -> list[Case]:
    g = rng(2006)
    out: list[Case] = []
    n = 30
    x = g.normal(size=(n, 2))
    held = g.normal(size=(6, 2))
    settings = [(0.5, 1e-2, 1.0, 4, 1.0, False), (1.0, 1e-1, 10.0, 6, 0.5, True), (0.5, 1e-3, 0.0, 4, 1.0, False)]
    for classes in [2, 3]:
        y = np.floor(classes * (np.arctan2(x[:, 1], x[:, 0]) + np.pi) / (2.0 * np.pi)).astype(np.float64)
        labelled = np.zeros(n)
        labelled[np.arange(0, n, 3)] = 1.0
        given = np.where(labelled == 1.0, y, -1.0)
        outputs = 1 if classes == 2 else classes
        targets = np.zeros((n, outputs))
        for i in np.nonzero(labelled)[0]:
            if classes == 2:
                targets[i, 0] = 1.0 if y[i] == 1.0 else -1.0
            else:
                targets[i] = -1.0
                targets[i, int(y[i])] = 1.0
        for gamma, gamma_a, gamma_i, neighbours, graph_gamma, normalised in settings:
            f = decision(x, targets, labelled, held, gamma, gamma_a, gamma_i, neighbours, graph_gamma, normalised)
            out.append(
                case(
                    f"classifier/{classes}/{gamma_i:g}/{'normalised' if normalised else 'plain'}",
                    "classifier",
                    [x, given, held],
                    {"decision": f[:, 0] if outputs == 1 else f},
                    rtol=1e-9,
                    atol=1e-10,
                    gamma=gamma,
                    gammaA=gamma_a,
                    gammaI=gamma_i,
                    neighbours=neighbours,
                    graphGamma=graph_gamma,
                    normalised=normalised,
                )
            )
    yr = np.sin(2.0 * x[:, 0]) + 0.5 * x[:, 1]
    labelled = np.zeros(n)
    labelled[np.arange(1, n, 2)] = 1.0
    given = np.where(labelled == 1.0, yr, np.nan)
    targets = np.where(labelled == 1.0, yr, 0.0)[:, None]
    for gamma, gamma_a, gamma_i, neighbours, graph_gamma, normalised in settings:
        f = decision(x, targets, labelled, held, gamma, gamma_a, gamma_i, neighbours, graph_gamma, normalised)
        out.append(
            case(
                f"regressor/{gamma_i:g}/{'normalised' if normalised else 'plain'}",
                "regressor",
                [x, given, held],
                {"decision": f[:, 0]},
                rtol=1e-9,
                atol=1e-10,
                gamma=gamma,
                gammaA=gamma_a,
                gammaI=gamma_i,
                neighbours=neighbours,
                graphGamma=graph_gamma,
                normalised=normalised,
            )
        )
    return out
