"""Dynamic time warping methods: soft-DTW against the soft minimum over every alignment enumerated one by one; DTW
barycentre averaging against the plain iteration on dtw-python's warping paths; nearest neighbours against
scikit-learn's k-NN on dtw-python's distances; and ROCKET features against the definition written out in numpy."""

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
import numpy.typing as npt
from dtw import dtw
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.special import logsumexp, softmax
from sklearn.neighbors import KNeighborsClassifier

REFERENCE: dict[str, str] = {
    "dtw-python": version("dtw-python"),
    "scikit-learn": version("scikit-learn"),
    "numpy": np.__version__,
}

type Vec = npt.NDArray[np.float64]
type Path = list[tuple[int, int]]


def alignments(n: int, m: int) -> list[Path]:
    """Every monotone path from (0, 0) to (n - 1, m - 1) with steps down, right and diagonal."""
    if n == 1 and m == 1:
        return [[(0, 0)]]
    out: list[Path] = []
    for a, b in ((n - 1, m), (n, m - 1), (n - 1, m - 1)):
        if a >= 1 and b >= 1:
            out.extend([*path, (n - 1, m - 1)] for path in alignments(a, b))
    return out


def soft_reference(x: Vec, y: Vec, gamma: float) -> Vec:
    """The value and the expected alignment matrix."""
    paths = alignments(len(x), len(y))
    costs = np.asarray([sum((x[i] - y[j]) ** 2 for i, j in path) for path in paths])
    value = -gamma * logsumexp(-costs / gamma)
    weights = softmax(-costs / gamma)
    expected = np.zeros((len(x), len(y)))
    for weight, path in zip(weights, paths, strict=True):
        for i, j in path:
            expected[i, j] += weight
    return np.concatenate([[value], expected.ravel()])


@dataclass(frozen=True)
class Alignment:
    """What is read of dtw-python's result: the summed cost and the warping path."""

    distance: float
    index1: npt.NDArray[np.int64]
    index2: npt.NDArray[np.int64]


def align(a: Vec, b: Vec, window: int | None = None) -> Alignment:
    """dtw-python's alignment with squared local costs, every cell of the path counted once (the library is untyped)."""
    aligner: Any = dtw
    band: dict[str, object] = (
        {} if window is None else {"window_type": "sakoechiba", "window_args": {"window_size": window}}
    )
    found: Any = aligner(a, b, dist_method="sqeuclidean", step_pattern="symmetric1", **band)
    return Alignment(
        float(found.distance),
        np.asarray(found.index1, dtype=np.int64),
        np.asarray(found.index2, dtype=np.int64),
    )


def distance(a: Vec, b: Vec, window: int | None = None) -> float:
    """The square root of the least summed squared difference."""
    return float(np.sqrt(align(a, b, window).distance))


def barycentre_reference(series: Vec, start: Vec, steps: int) -> Vec:
    """The average after a number of steps and the mean squared distance to it."""
    centre = start.copy()
    for _ in range(steps):
        sums = np.zeros_like(centre)
        counts = np.zeros_like(centre)
        for s in series:
            found = align(centre, s)
            np.add.at(sums, found.index1, s[found.index2])
            np.add.at(counts, found.index1, 1.0)
        centre = sums / counts
    cost = np.mean([distance(centre, s) ** 2 for s in series])
    return np.concatenate([centre, [cost]])


def shapes(g: np.random.Generator, count: int, length: int) -> tuple[Vec, npt.NDArray[np.int64]]:
    """Noisy bumps, dips and steps at random times."""
    labels = np.arange(count) % 3
    out = g.normal(0, 0.3, (count, length))
    for i, label in enumerate(labels):
        at = int(g.integers(3, length - 8))
        if label == 2:
            out[i, at:] += 2.0
        else:
            out[i, at : at + 4] += 3.0 if label == 0 else -3.0
    return np.asarray(out), labels


def kernel_features(series: Vec, weights: Vec, bias: float, dilation: int, padding: int) -> tuple[float, float]:
    """The proportion of positive values and the largest of one kernel's output."""
    padded = np.concatenate([np.zeros(padding), series, np.zeros(padding)])
    span = (len(weights) - 1) * dilation
    out = np.asarray([bias + weights @ padded[i : i + span + 1 : dilation] for i in range(len(padded) - span)])
    return float(np.mean(out > 0)), float(out.max())


def cases() -> list[Case]:
    g = rng(131)
    out: list[Case] = []
    for name, n, m, gamma in (("small", 4, 5, 1.0), ("sharp", 5, 3, 0.05), ("smooth", 6, 6, 5.0)):
        x, y = g.normal(0, 1, n), g.normal(0, 1, m)
        out.append(case(f"soft-dtw/{name}", "softDtw", [x, y], soft_reference(x, y, gamma), rtol=1e-10, gamma=gamma))

    for name, window in (("open", None), ("band", 3)):
        a, b = g.normal(0, 1, (5, 20)), g.normal(0, 1, (4, 20))
        table = np.asarray([[distance(s, t, window) for t in b] for s in a])
        extra = {} if window is None else {"window": window}
        out.append(case(f"distances/{name}", "dtwDistances", [a, b], table, rtol=1e-10, **extra))

    for name, count, length, steps in (("walks", 6, 16, 4), ("shapes", 9, 24, 3)):
        series = np.cumsum(g.normal(0, 1, (count, length)), axis=1) if name == "walks" else shapes(g, count, length)[0]
        reference = barycentre_reference(series, series[0], steps)
        out.append(case(f"barycentre/{name}", "dtwBarycentre", [series, series[0]], reference, rtol=1e-10, steps=steps))

    for name, k, weighting in (("one", 1, "uniform"), ("five", 5, "uniform"), ("three-distance", 3, "distance")):
        train, labels = shapes(g, 30, 24)
        test, _ = shapes(g, 12, 24)
        among = np.asarray([[distance(s, t) for t in train] for s in train])
        across = np.asarray([[distance(s, t) for t in train] for s in test])
        model = KNeighborsClassifier(n_neighbors=k, metric="precomputed", weights=weighting)
        model.fit(among, labels)
        classes = np.asarray(model.predict(across), dtype=np.float64)
        shares = np.asarray(model.predict_proba(across), dtype=np.float64)
        reference = np.concatenate([classes, shares.ravel()])
        out.append(
            case(
                f"knn/{name}",
                "dtwKnn",
                [train, labels.astype(float), test],
                reference,
                rtol=1e-10,
                atol=1e-12,
                k=k,
                weights=weighting,
            )
        )

    for name, length in (("long", 60), ("short", 9)):
        series = g.normal(0, 1, (4, length))
        sizes = g.choice([7, 9, 11], 12)
        dilations = np.asarray([int(2 ** g.uniform(0, max(0.0, np.log2((length - 1) / (s - 1))))) for s in sizes])
        paddings = np.asarray(
            [
                (s - 1) * d // 2 if g.random() < 0.5 or length - (s - 1) * d < 1 else 0
                for s, d in zip(sizes, dilations, strict=True)
            ]
        )
        biases = g.uniform(-1, 1, 12)
        weights = [g.normal(0, 1, s) for s in sizes]
        weights = [w - w.mean() for w in weights]
        features = np.asarray(
            [
                [
                    v
                    for w, b, d, p in zip(weights, biases, dilations, paddings, strict=True)
                    for v in kernel_features(s, w, float(b), int(d), int(p))
                ]
                for s in series
            ]
        )
        padded = np.stack([np.pad(w, (0, 11 - len(w))) for w in weights])
        inputs = [
            series,
            padded,
            sizes.astype(float),
            biases,
            dilations.astype(float),
            paddings.astype(float),
        ]
        out.append(case(f"rocket/{name}", "rocket", inputs, features, rtol=1e-10, atol=1e-12))
    return out
