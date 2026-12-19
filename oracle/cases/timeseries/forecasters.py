"""The seasonal naive forecast from its closed form (Hyndman and Athanasopoulos, Forecasting: principles and practice,
5.5): each step ahead repeats the value a season before it in the last season, sigma is the root mean square of
`y[t] - y[t - m]`, and the normal interval at 95% has standard deviation `sigma sqrt(floor((h - 1) / m) + 1)` at step
`h`. Normal quantiles from scipy."""

import numpy as np
import numpy.typing as npt
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.stats import norm

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

type Vec = npt.NDArray[np.float64]


def seasonal_naive(y: Vec, period: int, horizon: int) -> dict[str, Vec]:
    """The forecast, its interval and sigma."""
    residuals = y[period:] - y[:-period]
    sigma = float(np.sqrt(np.mean(residuals**2)))
    h = np.arange(horizon)
    mean = y[len(y) - period + h % period]
    spread = sigma * np.sqrt(np.floor(h / period) + 1)
    z = float(norm.ppf(0.975))
    return {"mean": mean, "lower": mean - z * spread, "upper": mean + z * spread, "sigma": np.asarray([sigma])}


def cases() -> list[Case]:
    g = rng(31)
    n = 40
    t = np.arange(n)
    y = 10 + 0.2 * t + 3 * np.sin(2 * np.pi * t / 4) + g.normal(size=n)
    out: list[Case] = []
    for period in [1, 4]:
        out.append(
            case(
                f"seasonal-naive/{period}",
                "seasonalNaive",
                [y],
                seasonal_naive(y, period, 9),
                rtol=1e-12,
                atol=1e-12,
                period=period,
                horizon=9,
            )
        )
    return out
