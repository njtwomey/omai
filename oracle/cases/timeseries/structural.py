"""Structural time series against statsmodels' UnobservedComponents (approximate diffuse start, the first k_states terms
left out of the likelihood): at given variances the log-likelihood, the smoothed level, slope and season and the
forecasts with their variances (`at`), and the maximised likelihood of a fit (the engine's optimum must be at least as
high, within half a unit)."""

import warnings
from importlib.metadata import version
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.tsa.statespace.structural import UnobservedComponents

REFERENCE: dict[str, str] = {"statsmodels": version("statsmodels"), "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


class Model(NamedTuple):
    name: str
    trend: str
    seasonal: str
    period: int
    # The variances as irregular, level, slope, seasonal; a part the model lacks is ignored.
    variances: tuple[float, float, float, float]


MODELS: list[Model] = [
    Model("local-level", "level", "none", 0, (1.0, 0.3, 0.0, 0.0)),
    Model("local-linear", "local-linear", "none", 0, (0.8, 0.2, 0.05, 0.0)),
    Model("smooth", "smooth", "none", 0, (1.2, 0.0, 0.04, 0.0)),
    Model("dummy", "local-linear", "dummy", 4, (0.9, 0.2, 0.01, 0.1)),
    Model("dummy-12", "level", "dummy", 12, (0.7, 0.4, 0.0, 0.05)),
    Model("trigonometric", "local-linear", "trigonometric", 4, (0.9, 0.2, 0.01, 0.1)),
    Model("trigonometric-7", "level", "trigonometric", 7, (0.6, 0.3, 0.0, 0.02)),
]

TRENDS: dict[str, str] = {"level": "llevel", "local-linear": "lltrend", "smooth": "strend"}


def series(g: np.random.Generator, n: int, period: int) -> Vec:
    """A random walk with a seasonal pattern and noise."""
    t = np.arange(n)
    season = 2.0 * np.sin(2 * np.pi * t / period) if period else 0.0
    return np.asarray(10.0 + np.cumsum(g.normal(0.1, 0.5, n)) + season + g.normal(0, 1, n), dtype=np.float64)


def model_of(spec: Model, y: Vec) -> UnobservedComponents:
    options: dict[str, Any] = {"level": TRENDS[spec.trend]}
    if spec.seasonal == "dummy":
        options["seasonal"] = spec.period
    if spec.seasonal == "trigonometric":
        options["freq_seasonal"] = [{"period": spec.period}]
    return UnobservedComponents(y, **options)


def params_of(spec: Model) -> Vec:
    irregular, level, slope, seasonal = spec.variances
    values = [irregular]
    if spec.trend != "smooth":
        values.append(level)
    if spec.trend != "level":
        values.append(slope)
    if spec.seasonal != "none":
        values.append(seasonal)
    return np.asarray(values, dtype=np.float64)


def outputs(spec: Model, y: Vec, steps: int) -> Vec:
    """Log-likelihood, smoothed level, slope and season, then forecast means and variances."""
    model = model_of(spec, y)
    res: Any = model.smooth(params_of(spec))
    states = np.asarray(res.smoothed_state)
    trend_states = 1 if spec.trend == "level" else 2
    design = np.asarray(model.ssm["design"]).reshape(-1)
    season = design[trend_states:] @ states[trend_states:]
    slope = states[1] if trend_states == 2 else np.zeros(len(y))
    forecast: Any = res.get_forecast(steps)
    parts = [[float(res.llf)], states[0], slope, season, forecast.predicted_mean, forecast.var_pred_mean]
    return np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1) for p in parts])


def cases() -> list[Case]:
    g = rng(53)
    out: list[Case] = []
    steps = 10
    for spec in MODELS:
        y = series(g, 72, spec.period)
        structure = {"trend": spec.trend, "seasonal": spec.seasonal, "period": spec.period}
        variances = dict(zip(["irregular", "level", "slope", "seasonal"], spec.variances, strict=True))
        if spec.trend == "smooth":
            variances["level"] = 0.0
        if spec.trend == "level":
            variances["slope"] = 0.0
        if spec.seasonal == "none":
            variances["seasonal"] = 0.0
        for label, observed in [("at", y), ("missing", np.where(np.arange(72) % 11 == 5, np.nan, y))]:
            if label == "missing" and spec.name not in ("local-linear", "dummy"):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                flat = outputs(spec, observed, steps)
            out.append(
                case(
                    f"{label}/{spec.name}",
                    "structuralAt",
                    [observed],
                    flat,
                    rtol=1e-6,
                    atol=1e-6,
                    steps=steps,
                    structure=structure,
                    variances=variances,
                )
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit: Any = model_of(spec, y).fit(disp=False, maxiter=500)
        out.append(
            case(
                f"fit/{spec.name}",
                "structuralFitBound",
                [y],
                np.array([float(fit.llf)]),
                rtol=0.0,
                atol=0.0,
                structure=structure,
            )
        )
    return out
