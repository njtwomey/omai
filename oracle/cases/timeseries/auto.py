"""The pieces of the automatic model choice against statsmodels: how often a series is differenced (its STL and its
KPSS with the lags of R's `ndiffs`), the AIC of every ARMA order on a grid (`arma_order_select_ic`) and the corrected
AIC of the ETS structures (`ETSModel`; the engine's fit of each must be at least as good, within half a unit)."""

import warnings
from importlib.metadata import version
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import arma_order_select_ic, kpss

REFERENCE: dict[str, str] = {"statsmodels": version("statsmodels"), "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


def differences(y: Vec, period: int) -> Vec:
    """d, D, the strength of the season (0 without one) and the last KPSS statistic."""
    z = y
    seasonal = 0
    strength = 0.0
    if period >= 2:
        parts: Any = STL(y, period=period, seasonal=11).fit()
        both = np.asarray(parts.seasonal) + np.asarray(parts.resid)
        strength = max(0.0, 1.0 - float(np.var(parts.resid, ddof=1)) / float(np.var(both, ddof=1)))
        if strength > 0.64:
            seasonal = 1
            z = z[period:] - z[:-period]
    d = 0
    while True:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p, *_ = kpss(z, regression="c", nlags=int(3 * np.sqrt(len(z)) / 13))
        if not p < 0.05 or d >= 2:
            break
        z = np.diff(z)
        d += 1
    return np.array([d, seasonal, strength, float(stat)])


def series(g: np.random.Generator) -> list[tuple[str, int, Vec]]:
    n = 96
    t = np.arange(n)
    noise = g.normal(size=n)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.5 * ar[i - 1] + noise[i]
    walk = np.cumsum(g.normal(size=n))
    drift = np.cumsum(0.4 + g.normal(size=n))
    twice = np.cumsum(np.cumsum(g.normal(size=n)))
    season = 30 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12) + g.normal(0, 0.5, n)
    return [
        ("stationary", 1, np.asarray(10 + ar)),
        ("walk", 1, np.asarray(walk)),
        ("drift", 1, np.asarray(drift)),
        ("twice", 1, np.asarray(twice)),
        ("seasonal", 12, np.asarray(season)),
        ("noisy-season", 4, np.asarray(20 + np.sin(2 * np.pi * t / 4) + 2 * g.normal(size=n))),
    ]


ETS: list[tuple[str, str, str | None, bool, str | None]] = [
    ("ETS(A,N,N)", "add", None, False, None),
    ("ETS(A,N,A)", "add", None, False, "add"),
    ("ETS(A,A,N)", "add", "add", False, None),
    ("ETS(A,A,A)", "add", "add", False, "add"),
    ("ETS(A,Ad,N)", "add", "add", True, None),
    ("ETS(A,Ad,A)", "add", "add", True, "add"),
]


def ets_aicc(y: Vec, period: int) -> Vec:
    """The corrected AIC of every additive structure, with the variance counted as a parameter."""
    out: list[float] = []
    for _, error, trend, damped, seasonal in ETS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit: Any = ETSModel(
                pd.Series(y),
                error=error,
                trend=trend,
                damped_trend=damped,
                seasonal=seasonal,
                seasonal_periods=period if seasonal else None,
            ).fit(disp=False, maxiter=2000)
        k = len(np.asarray(fit.params)) + 1
        n = len(y)
        out.append(float(-2 * fit.llf + 2 * k + 2 * k * (k + 1) / (n - k - 1)))
    return np.array(out)


def cases() -> list[Case]:
    g = rng(71)
    out: list[Case] = []
    for name, period, y in series(g):
        out.append(
            case(
                f"differences/{name}",
                "differences",
                [y],
                differences(y, period),
                rtol=1e-7,
                atol=1e-9,
                period=period,
            )
        )
    # An ARMA(2,1) about a mean: the AIC of every order up to (2, 2).
    e = g.normal(size=160)
    x = np.zeros(160)
    for i in range(2, 160):
        x[i] = 0.6 * x[i - 1] - 0.3 * x[i - 2] + e[i] + 0.4 * e[i - 1]
    x = x + 4.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid: Any = arma_order_select_ic(x, max_ar=2, max_ma=2, ic="aic", trend="c")
    out.append(
        case("grid/arma21", "armaGrid", [x], np.asarray(grid.aic, dtype=np.float64).reshape(-1), rtol=1e-5, atol=1e-3)
    )
    t = np.arange(72)
    y = np.asarray(50 + 0.5 * t + 6 * np.sin(2 * np.pi * t / 4) + g.normal(0, 1.5, 72))
    out.append(case("ets/seasonal", "etsCriteria", [y], ets_aicc(y, 4), rtol=0.0, atol=0.0, period=4))
    # An ARMA(1,1) about a level that KPSS keeps undifferenced (its p-value is above 0.05), so the forecaster, which
    # chooses d itself, searches the same grid; on the ARMA(2,1) above KPSS rejects at p = 0.037 and asks for d = 1.
    e = g.normal(size=200)
    x = np.zeros(200)
    for i in range(1, 200):
        x[i] = 0.5 * x[i - 1] + e[i] + 0.3 * e[i - 1]
    x = x + 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        level_p = float(kpss(x, regression="c", nlags=int(3 * np.sqrt(len(x)) / 13))[1])
        grid = arma_order_select_ic(x, max_ar=2, max_ma=2, ic="aic", trend="c")
    if level_p < 0.05:
        raise ValueError("the level series needs a difference by KPSS")
    out.append(
        case(
            "grid/arma11-level",
            "armaGridLevel",
            [x],
            np.asarray(grid.aic, dtype=np.float64).reshape(-1),
            rtol=1e-5,
            atol=1e-3,
        )
    )
    return out
