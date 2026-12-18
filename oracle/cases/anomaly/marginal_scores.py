"""HBOS, ECOD and COPOD (anomaly/marginal-scores.ts), written out from the papers in numpy and scipy.

pyod has all three but is not installed, so the references are the definitions, using numpy's own histograms,
quantiles and searches and scipy's skewness (not the library's code paths).

HBOS (Goldstein and Dengel 2012): a histogram per feature (numpy's bin rule or a bin count), heights divided by the
tallest bin, the score of a row the sum over features of minus the log of the height of the bin its value falls in. An
empty bin and any value outside the training range take the height of half an observation (0.5 / the tallest count).
With dynamic bins the edges are quantiles of the feature (duplicates dropped), the heights are densities (count /
width) and the floor is half an observation spread over the average bin width.

ECOD (Li et al. 2022) and COPOD (Li et al. 2020): per feature the left tail probability (#{X <= z} + 1) / (n + 1) and
the right tail probability (#{X >= z} + 1) / (n + 1) of the n training values, a query counting as one more
observation (a training row scored in-sample has #{X <= z} / n and #{X >= z} / n); the score of a row is the largest
of three sums over features of minus the log of a tail probability: the left tails, the right tails and, per feature,
the tail on the side the skewness points away from (the left tail where the training skewness is negative). The
threshold is the (1 - contamination) quantile of the in-sample scores and the decision function is the threshold minus
the score."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.stats import skew

REFERENCE: dict[str, str] = {"numpy": np.__version__}

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]

TOL = {"rtol": 1e-10, "atol": 1e-11}


def hbos_terms(train: Matrix, query: Matrix, bins: int | str, dynamic: bool, floor: float) -> Matrix:
    """Minus the log of the height of each query value's bin, per feature: `[len(query), d]`."""
    out = np.zeros(query.shape)
    for j in range(train.shape[1]):
        column = train[:, j]
        if dynamic:
            k = bins if isinstance(bins, int) else len(np.histogram_bin_edges(column, bins=bins)) - 1
            cuts = np.unique(np.quantile(column, np.linspace(0.0, 1.0, k + 1)))
            counts, edges = np.histogram(column, bins=cuts if len(cuts) >= 2 else 1)
            mass = counts / np.diff(edges)
            floor_mass = floor / ((edges[-1] - edges[0]) / len(counts))
        else:
            counts, edges = np.histogram(column, bins=bins)
            mass = counts.astype(np.float64)
            floor_mass = floor
        top = mass.max()
        heights = np.maximum(mass, floor_mass) / top
        z = query[:, j]
        where = np.clip(np.searchsorted(edges[1:-1], z, side="right"), 0, len(heights) - 1)
        inside = (z >= edges[0]) & (z <= edges[-1])
        out[:, j] = -np.log(np.where(inside, heights[where], floor_mass / top))
    return out


def tail_terms(train: Matrix, query: Matrix, in_sample: bool) -> tuple[Matrix, Matrix, Matrix]:
    """Minus the log of the left tail, the right tail and the skewness-chosen tail, per feature."""
    n = train.shape[0]
    extra = 0 if in_sample else 1
    left = np.zeros(query.shape)
    right = np.zeros(query.shape)
    for j in range(train.shape[1]):
        column = np.sort(train[:, j])
        z = query[:, j]
        at_most = np.searchsorted(column, z, side="right")
        at_least = n - np.searchsorted(column, z, side="left")
        left[:, j] = -np.log(np.maximum(at_most + extra, 1) / (n + extra))
        right[:, j] = -np.log(np.maximum(at_least + extra, 1) / (n + extra))
    negative = skew(train, axis=0) < 0
    return left, right, np.where(negative, left, right)


def ecod_scores(train: Matrix, query: Matrix, in_sample: bool) -> Vector:
    left, right, skewed = tail_terms(train, query, in_sample)
    return np.maximum(np.maximum(left.sum(axis=1), right.sum(axis=1)), skewed.sum(axis=1))


def data(g: np.random.Generator) -> tuple[Matrix, Matrix]:
    """Three features: right-skewed, left-skewed and a rounded normal (so there are ties); a few rows far out."""
    n = 110
    x = np.column_stack([g.exponential(1.0, n), -g.exponential(2.0, n), np.round(g.normal(0, 1, n), 1)])
    x[:4] = [[6.0, -9.0, 3.5], [5.0, 0.5, -3.0], [0.2, -11.0, 0.0], [7.0, -0.1, 4.0]]
    q = np.array(
        [[0.1, -0.2, 0.0], [3.0, -6.0, 2.0], [0.5, -1.0, 0.1], [20.0, -30.0, 9.0], [-1.0, 1.0, -9.0], [1.2, -2.4, 0.6]]
    )
    return x, q


def cases() -> list[Case]:
    g = rng(2012)
    x, q = data(g)
    out: list[Case] = []
    for name, bins, dynamic in [("sqrt", "sqrt", False), ("8", 8, False), ("fd", "fd", False), ("dynamic6", 6, True)]:
        terms_train = hbos_terms(x, x, bins, dynamic, 0.5)
        threshold = float(np.quantile(terms_train.sum(axis=1), 0.9))
        terms = hbos_terms(x, q, bins, dynamic, 0.5)
        scores = terms.sum(axis=1)
        out.append(
            case(
                f"hbos/{name}",
                "hbos",
                [x, q],
                {
                    "featureScores": terms,
                    "scores": scores,
                    "decision": threshold - scores,
                    "predict": np.where(scores > threshold, -1.0, 1.0),
                    "threshold": np.asarray(threshold),
                },
                **TOL,
                bins=bins,
                dynamic=dynamic,
                floor=0.5,
                contamination=0.1,
            )
        )
    left, right, skewed = tail_terms(x, q, False)
    scores = ecod_scores(x, q, False)
    in_sample = ecod_scores(x, x, True)
    threshold = float(np.quantile(in_sample, 0.9))
    out.append(
        case(
            "ecod",
            "ecod",
            [x, q],
            {
                "scores": scores,
                "inSample": in_sample,
                "left": left,
                "right": right,
                "skewed": skewed,
                "decision": threshold - scores,
                "predict": np.where(scores > threshold, -1.0, 1.0),
                "threshold": np.asarray(threshold),
            },
            **TOL,
            contamination=0.1,
        )
    )
    return out
