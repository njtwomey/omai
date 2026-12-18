"""The Theta method against statsmodels' ThetaModel (a least-squares slope and exponential smoothing from the first
value): whether a season is taken out, the slope, the smoothing weight and the forecasts."""

import warnings
from importlib.metadata import version
from typing import Any

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.tsa.forecasting.theta import ThetaModel

REFERENCE: dict[str, str] = {"statsmodels": version("statsmodels"), "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


def series(g: np.random.Generator) -> list[tuple[str, int, Vec]]:
    n = 72
    t = np.arange(n)
    walk = np.cumsum(g.normal(0, 1, n))
    season = np.sin(2 * np.pi * t / 4)
    return [
        ("trend", 1, np.asarray(20 + 0.3 * t + g.normal(0, 2, n))),
        ("season", 4, np.asarray((40 + 0.5 * t) * (1 + 0.2 * season) + g.normal(0, 1, n))),
        ("season-12", 12, np.asarray(100 + t + 20 * np.sin(2 * np.pi * t / 12) + g.normal(0, 3, n))),
        ("no-season", 4, np.asarray(50 + walk)),
        ("signed", 4, np.asarray(0.2 * t + 5 * season + g.normal(0, 1, n) - 8)),
    ]


def outputs(y: Vec, period: int, steps: int, theta: float) -> Vec:
    """Whether a season was taken out, the slope, the weight and the forecasts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ThetaModel(y, period=period, deseasonalize=period > 1)
        result: Any = model.fit()
        forecast = np.asarray(result.forecast(steps, theta=theta), dtype=np.float64)
        parts: Any = result.forecast_components(steps)
    seasonal = period > 1 and not np.allclose(parts["seasonal"], 1.0 if model.method.startswith("mul") else 0.0)
    b0, alpha = np.asarray(result.params, dtype=np.float64)
    return np.concatenate([[float(seasonal), b0, alpha], forecast])


def cases() -> list[Case]:
    g = rng(97)
    out: list[Case] = []
    steps = 8
    for name, period, y in series(g):
        for theta in (2.0, 3.0):
            out.append(
                case(
                    f"theta-{theta:g}/{name}",
                    "theta",
                    [y],
                    outputs(y, period, steps, theta),
                    rtol=1e-4,
                    atol=1e-4,
                    period=period,
                    steps=steps,
                    theta=theta,
                )
            )
    return out
