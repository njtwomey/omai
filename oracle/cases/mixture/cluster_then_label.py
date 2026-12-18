"""Cluster-then-label against scikit-learn's GaussianMixture and numpy: the clustering is scikit-learn's (EM from given
initial parameters, to a tight tolerance, on all the rows with the labels unread), and the naming is numpy's: the
responsibility each cluster receives from the rows of each class, the class with the most as the cluster's name (none
if that is under a millionth of a row), and the
class probabilities of a point from its responsibilities summed over the clusters of each class. Cases where a class
splits over two clusters, where a cluster has no labelled row and where the classes overlap (the cluster assumption is
broken) run through the naming alone (given scikit-learn's responsibilities) and through the whole estimator."""

import numpy as np
import sklearn
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.mixture import GaussianMixture

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


MIN_MASS = 1e-6


def naming(
    resp: FloatArray, y: FloatArray, queries: FloatArray, classes: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The class of each cluster (-1 for none), the labelled mass by class, the purity, and the query probabilities."""
    labelled = y >= 0
    hot = ((y[:, None] == classes[None, :]) & labelled[:, None]).astype(np.float64)
    mass: NDArray[np.float64] = resp.T @ hot
    top = mass.max(axis=1)
    named = top > MIN_MASS
    cluster_class = np.where(named, classes[mass.argmax(axis=1)], -1.0)
    purity = np.where(named, top / np.where(named, mass.sum(axis=1), 1.0), 0.0)
    assign = (cluster_class[:, None] == classes[None, :]).astype(np.float64)
    per = queries @ assign
    total = per.sum(axis=1, keepdims=True)
    proba = np.where(total > 0, per / np.where(total > 0, total, 1.0), 1.0 / classes.size)
    return cluster_class, mass, purity, proba


def scenario(
    g: np.random.Generator, centres: FloatArray, sizes: list[int], spread: float, classes_of: list[int], few: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Rows about the centres, the class of each row from its centre, and labels kept on `few` rows of each centre."""
    xs: list[FloatArray] = []
    ys: list[FloatArray] = []
    for c, n in enumerate(sizes):
        xs.append(centres[c] + g.normal(scale=spread, size=(n, centres.shape[1])))
        label = np.full(n, float(classes_of[c]))
        label[few:] = -1.0
        ys.append(label)
    held = np.vstack([centres[c] + g.normal(scale=spread, size=(6, centres.shape[1])) for c in range(len(sizes))])
    return np.vstack(xs), np.concatenate(ys), held


def cases() -> list[Case]:
    g = rng(8803)
    out: list[Case] = []
    plans: list[tuple[str, FloatArray, list[int], float, list[int], int]] = [
        ("two-clumps", np.array([[-3.0, 0.0], [3.0, 1.0]]), [30, 30], 0.8, [0, 1], 4),
        ("split-class", np.array([[-4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]), [30, 30, 30], 0.7, [0, 0, 1], 4),
        ("unnamed", np.array([[-4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]), [30, 30, 30], 0.7, [0, 1, 1], 0),
        ("overlap", np.array([[-1.0, 0.0], [1.0, 0.0]]), [40, 40], 1.2, [0, 1], 6),
    ]
    for name, centres, sizes, spread, classes_of, few in plans:
        k, d = centres.shape
        x, y, held = scenario(g, centres, sizes, spread, classes_of, few)
        if name == "unnamed":
            # Labels only on the first two clusters: the third has none.
            y = np.full(x.shape[0], -1.0)
            y[:5] = 0.0
            y[30:35] = 1.0
        weights0 = np.full(k, 1.0 / k)
        means0 = centres + g.normal(scale=0.4, size=(k, d))
        cov0 = np.stack([np.eye(d) * (1.0 + 0.3 * j) for j in range(k)])
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            weights_init=weights0,
            means_init=means0,
            precisions_init=np.linalg.inv(cov0),
            tol=1e-10,
            max_iter=500,
            reg_covar=1e-6,
        ).fit(x)
        classes = np.unique(y[y >= 0])
        resp = np.asarray(model.predict_proba(x), dtype=np.float64)
        resp_held = np.asarray(model.predict_proba(held), dtype=np.float64)
        cluster_class, mass, purity, proba = naming(resp, y, resp_held, classes)
        out.append(
            case(
                f"naming/{name}",
                "naming",
                [resp, y, resp_held],
                {"clusterClass": cluster_class, "mass": mass, "purity": purity, "proba": proba},
                rtol=1e-10,
                atol=1e-12,
            )
        )
        # The estimator: the same clustering from the same start, then the naming, and what it says of the rows.
        _, _, _, proba_train = naming(resp, y, resp, classes)
        guess = classes[proba_train.argmax(axis=1)]
        known = y >= 0
        out.append(
            case(
                f"estimator/{name}",
                "estimator",
                [x, y, held, weights0, means0, cov0],
                {
                    "weights": np.asarray(model.weights_, dtype=np.float64),
                    "means": np.asarray(model.means_, dtype=np.float64),
                    "clusterClass": cluster_class,
                    "mass": mass,
                    "predictProba": proba,
                    "labels": classes[proba.argmax(axis=1)],
                    "transduction": np.where(known, y, guess),
                    "labelledAccuracy": np.array(float(np.mean(guess[known] == y[known]))),
                },
                rtol=1e-6,
                atol=1e-8,
            )
        )
    return out
