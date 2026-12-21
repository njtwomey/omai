"""The stochastic-gradient linear regressor against scikit-learn's SGDRegressor, the examples in data order (no shuffle)
and no stopping rule, for a fixed number of epochs: the squared, Huber and epsilon-insensitive losses, the L2, L1 and
elastic-net penalties, the constant, inverse-scaling and "optimal" schedules, and the averaged iterate. Coefficients,
intercept and predictions at new rows. The average is fixtured without an L1 part: scikit-learn keeps it lazily, exact
only for the gradient step and the L2 scaling, so with the L1 truncation its average is not the mean of the iterates,
which the engine reports."""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.linear_model import SGDRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}

# scikit-learn accepts None for the tolerance (no stopping rule); its stubs type it as float.
NONE: Any = None

SETTINGS: list[dict[str, Any]] = [
    {
        "loss": "squared",
        "penalty": "l2",
        "alpha": 1e-3,
        "l1Ratio": 0.15,
        "learningRate": "invscaling",
        "eta0": 0.05,
        "epsilon": 0.1,
        "epochs": 5,
        "average": False,
    },
    {
        "loss": "huber",
        "penalty": "elasticnet",
        "alpha": 0.01,
        "l1Ratio": 0.3,
        "learningRate": "optimal",
        "eta0": 0.01,
        "epsilon": 0.5,
        "epochs": 3,
        "average": False,
    },
    {
        "loss": "epsilon",
        "penalty": "l1",
        "alpha": 0.05,
        "l1Ratio": 1.0,
        "learningRate": "constant",
        "eta0": 0.05,
        "epsilon": 0.1,
        "epochs": 4,
        "average": False,
    },
    {
        "loss": "squared",
        "penalty": "none",
        "alpha": 1e-4,
        "l1Ratio": 0.15,
        "learningRate": "constant",
        "eta0": 0.02,
        "epsilon": 0.1,
        "epochs": 3,
        "average": True,
    },
    {
        "loss": "huber",
        "penalty": "l2",
        "alpha": 0.02,
        "l1Ratio": 0.15,
        "learningRate": "invscaling",
        "eta0": 0.05,
        "epsilon": 0.5,
        "epochs": 3,
        "average": True,
    },
]

LOSSES: dict[str, str] = {"squared": "squared_error", "huber": "huber", "epsilon": "epsilon_insensitive"}


def cases() -> list[Case]:
    g = rng(1952)
    n = 40
    x = g.normal(size=(n, 3))
    y = 0.7 + x @ np.array([1.5, -2.0, 0.0]) + 0.3 * g.normal(size=n)
    q = g.normal(size=(6, 3))
    out: list[Case] = []
    for k, s in enumerate(SETTINGS):
        penalty: Any = None if s["penalty"] == "none" else s["penalty"]
        model = SGDRegressor(
            loss=LOSSES[s["loss"]],
            penalty=penalty,
            alpha=s["alpha"],
            l1_ratio=s["l1Ratio"],
            learning_rate=s["learningRate"],
            eta0=s["eta0"],
            power_t=0.25,
            epsilon=s["epsilon"],
            max_iter=s["epochs"],
            tol=NONE,
            shuffle=False,
            average=s["average"],
        ).fit(x, y)
        out.append(
            case(
                f"sgd/{k}/{s['loss']}-{s['penalty']}-{s['learningRate']}{'-average' if s['average'] else ''}",
                "sgd",
                [x, y, q],
                {
                    "coef": np.asarray(model.coef_, dtype=np.float64),
                    "intercept": np.asarray(model.intercept_, dtype=np.float64)[0],
                    "predict": np.asarray(model.predict(q), dtype=np.float64),
                },
                rtol=1e-10,
                atol=1e-12,
                **s,
            )
        )
    return out
