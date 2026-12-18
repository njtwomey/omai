"""The covariance estimators of covariance/shrinkage.ts against scikit-learn: the empirical covariance, fixed shrinkage,
Ledoit-Wolf and OAS, each fitted on correlated rows with a shifted mean and then asked for what the estimator exposes:
the location, covariance, precision and shrinkage intensity, the squared Mahalanobis distances of held-out rows and the
mean Gaussian log likelihood of them (`score`). The covariance and the intensity of each estimator are also fixtured in
stats/covariance; what is new here is the precision, the location and the two verbs."""

from importlib.metadata import version

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf, ShrunkCovariance

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}

# Closed forms and direct linear algebra: the precision is a pseudo-inverse in scikit-learn and a Cholesky inverse here.
TOL = {"rtol": 1e-9, "atol": 1e-10}


def cases() -> list[Case]:
    g = rng(2718)
    mixing = np.array([[1.0, 0.5, 0.0, 0.2], [0.0, 1.0, 0.4, 0.0], [0.0, 0.0, 0.8, 0.3], [0.0, 0.0, 0.0, 0.6]])
    shift = np.array([2.0, -1.0, 0.5, 3.0])
    x = g.normal(size=(40, 4)) @ mixing + shift
    held = g.normal(size=(15, 4)) @ mixing + shift
    out: list[Case] = []
    for centred in [False, True]:
        models = {
            "empirical": EmpiricalCovariance(assume_centered=centred),
            "shrunk": ShrunkCovariance(assume_centered=centred, shrinkage=0.25),
            "ledoit-wolf": LedoitWolf(assume_centered=centred),
            "oas": OAS(assume_centered=centred),
        }
        for method, model in models.items():
            model.fit(x)
            # ShrunkCovariance keeps its fixed intensity as `shrinkage`, the data-driven ones as `shrinkage_`.
            shrinkage = (
                model.shrinkage if isinstance(model, ShrunkCovariance) else float(getattr(model, "shrinkage_", 0.0))
            )
            out.append(
                case(
                    f"{method}/{'centred' if centred else 'raw'}",
                    "estimator",
                    [x, held],
                    {
                        "location": np.asarray(model.location_),
                        "covariance": np.asarray(model.covariance_),
                        "precision": np.asarray(model.precision_),
                        "shrinkage": np.asarray(shrinkage),
                        "mahalanobis": np.asarray(model.mahalanobis(held)),
                        "score": np.asarray(float(model.score(held))),
                    },
                    **TOL,
                    method=method,
                    assumeCentered=centred,
                    fixedShrinkage=0.25,
                )
            )
    return out
