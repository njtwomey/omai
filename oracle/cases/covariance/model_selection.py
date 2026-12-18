"""Choosing a covariance estimator by held-out likelihood (covariance/model-selection.ts) against scikit-learn.

Rows are dealt to folds in turn (row i to fold i mod k), as the library does without a key. Each candidate that
scikit-learn has (the empirical covariance, Ledoit-Wolf and OAS) is fitted on the training folds and scored on the
held-out fold by `score`, the mean Gaussian log likelihood; the fold scores are averaged weighted by the rows of the
folds. The outputs are the fold scores and means of those three candidates, the best of the three by mean score and
that candidate refitted on all the data. The library's other candidates (the linear shrinkage targets, nonlinear
shrinkage and the denoised correlation matrix) are fixtured in their own files and have no scikit-learn counterpart."""

from importlib.metadata import version

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}

# Closed-form fits and a log likelihood: direct linear algebra.
TOL = {"rtol": 1e-9, "atol": 1e-10}

NAMES = ["empirical", "ledoit-wolf", "oas"]


def factor_rows(seed: int, n: int, p: int) -> npt.NDArray[np.float64]:
    """Rows with two strong common factors, independent noise and a shifted mean."""
    g = rng(seed)
    load = g.normal(size=(p, 2)) * 1.5
    return np.asarray(g.normal(size=(n, 2)) @ load.T + g.normal(size=(n, p)) + g.uniform(-1, 1, p), dtype=np.float64)


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, n, p, folds in [("tall", 5, 150, 3, 5), ("wide", 6, 36, 12, 4)]:
        x = factor_rows(seed, n, p)
        fold = np.arange(n) % folds
        weights = np.array([(fold == k).sum() for k in range(folds)], dtype=np.float64)
        per_fold = np.zeros((3, folds))
        for c, estimator in enumerate([EmpiricalCovariance, LedoitWolf, OAS]):
            for k in range(folds):
                per_fold[c, k] = estimator().fit(x[fold != k]).score(x[fold == k])
        means = per_fold @ weights / weights.sum()
        best = int(np.argmax(means))
        refit = [EmpiricalCovariance, LedoitWolf, OAS][best]().fit(x)
        out.append(
            case(
                name,
                "selection",
                [x],
                {
                    "foldScores": per_fold,
                    "means": means,
                    "bestCovariance": np.asarray(refit.covariance_),
                    "bestLocation": np.asarray(refit.location_),
                },
                **TOL,
                folds=folds,
                best=NAMES[best],
            )
        )
        # The estimator scores all of the library's candidates; the three that scikit-learn has come first.
        out.append(case(f"{name}/estimator", "estimator", [x], {"means": means}, **TOL, folds=folds))
    return out
