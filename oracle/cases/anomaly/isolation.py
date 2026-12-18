"""The isolation forest and the extended isolation forest (anomaly/isolation.ts) against scikit-learn's IsolationForest.

The trees are random, so the scores of two forests agree only in expectation. The reference is the average over twenty
seeds of scikit-learn's anomaly score (the negative of its `score_samples`) for 300 trees of 64 rows each, and the
tolerance on a score is 4.5 times the largest standard deviation of one forest's score over the seeds, which is about
what a single engine forest differs from that average by. Two rank checks go with it, both stable under the
randomness: the Spearman correlation of the engine's scores with the reference average must reach a floor set from
scikit-learn's own spread (the lowest correlation of one of its forests with the average of the others, less 0.03),
and the rows the reference ranks as the most anomalous must be the ones the engine ranks so.

The extended isolation forest with an extension level of 0 splits on one coordinate at a threshold uniform in the
node's range, which is the isolation forest, so it is held to the same average. With hyperplane splits (Hariri, Kind
and Brunner 2019; the `eif` package is not installed) the scores differ from the axis-parallel forest in size but not
in what they rank as anomalous, so only the rank checks apply. The average path length c(n) is compared with
scikit-learn's own `_average_path_length` exactly."""

from collections.abc import Callable
from importlib import import_module
from typing import cast

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.stats import spearmanr
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import IsolationForest

REFERENCE: dict[str, str] = {"scikit-learn": sklearn_version, "numpy": np.__version__}

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]

TREES, SAMPLES, SEEDS, OUTLIERS = 300, 64, 20, 8

# scikit-learn's own average path length is private to its module, so it is looked up by name and typed by what it maps.
average_path_length: Callable[[Vector], Vector] = import_module("sklearn.ensemble._iforest")._average_path_length


def data(g: np.random.Generator) -> tuple[Matrix, Matrix]:
    """Two blobs of 80 rows and eight rows spread out on a ring; the queries run from the blob centres outwards."""
    blobs = np.concatenate([g.normal([-3, 0], 0.7, (80, 2)), g.normal([3, 0], 0.9, (80, 2))])
    angles = np.linspace(0.3, 6.0, OUTLIERS)
    ring = np.column_stack([np.cos(angles), np.sin(angles)]) * np.linspace(6.0, 12.0, OUTLIERS)[:, None]
    q = np.array([[-3.0, 0.0], [3.0, 0.0], [0.0, 0.0], [0.0, 3.0], [-3.0, 5.0], [8.0, 8.0], [-15.0, 0.0]])
    return np.vstack([blobs, ring]), q


def scores_of(x: Matrix, rows: Matrix, seed: int) -> Vector:
    # scikit-learn's constructor is typed from its default "auto", but an integer is a row count.
    forest = IsolationForest(n_estimators=TREES, max_samples=cast(str, SAMPLES), random_state=seed).fit(x)
    return np.asarray(-forest.score_samples(rows))


def cases() -> list[Case]:
    g = rng(2008)
    x, q = data(g)
    both = np.vstack([x, q])
    runs = np.stack([scores_of(x, both, seed) for seed in range(SEEDS)])
    average = runs.mean(axis=0)
    spread = float(runs.std(axis=0).max())
    floor = min(
        float(spearmanr(runs[s, : len(x)], np.delete(runs, s, axis=0).mean(axis=0)[: len(x)]).statistic)
        for s in range(SEEDS)
    )
    n_x = len(x)
    top = np.sort(np.argsort(-average[:n_x])[:OUTLIERS]).astype(np.float64)
    common = {
        "trees": TREES,
        "samples": SAMPLES,
        "minSpearman": floor - 0.03,
        "top": top,
    }
    out: list[Case] = []
    out.append(
        case(
            "path-length",
            "pathLength",
            [np.array([0, 1, 2, 3, 4, 5, 8, 10, 32, 64, 100, 256, 1000, 100000], dtype=np.float64)],
            _path_lengths(),
            rtol=1e-12,
            atol=1e-12,
        )
    )
    for name, extended, level, strict in [
        ("standard", False, None, True),
        ("extended/level0", True, 0, True),
        ("extended/full", True, 1, False),
    ]:
        params = {**common, "extended": extended, "strict": strict, "outliers": OUTLIERS}
        if level is not None:
            params["extensionLevel"] = level
        out.append(
            case(
                f"forest/{name}",
                "forest",
                [x, q],
                {"scores": average[:n_x], "novel": average[n_x:]},
                rtol=0.0,
                atol=4.5 * spread,
                **params,
            )
        )
    return out


def _path_lengths() -> Vector:
    n = np.array([0, 1, 2, 3, 4, 5, 8, 10, 32, 64, 100, 256, 1000, 100000], dtype=np.float64)
    return np.asarray(average_path_length(n))
