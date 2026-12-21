"""The lag forecaster with its default linear regression against statsmodels' AutoReg: least squares of each value on
the values a few steps before it and a constant, fitted to the whole series, and the forecast made one step at a time
with each prediction taking the place of a lag. With first differences the regression is AutoReg's on the differenced
series and the forecast of the values is the last value plus the running sum of the forecast changes. The residuals
are AutoReg's, one per row the regression was fitted to."""

from typing import Any

import numpy as np
import statsmodels
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from statsmodels.tsa.ar_model import AutoReg

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def forecast(y: FloatArray, lags: list[int], difference: int, horizon: int) -> tuple[FloatArray, FloatArray]:
    """The forecast of the values and the residuals of the regression."""
    z = np.diff(y) if difference == 1 else y
    fit: Any = AutoReg(z, lags=lags, trend="c").fit()
    ahead = np.asarray(fit.predict(start=len(z), end=len(z) + horizon - 1), dtype=np.float64)
    if difference == 1:
        ahead = y[-1] + np.cumsum(ahead)
    return ahead, np.asarray(fit.resid, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(1927)
    n = 80
    e = g.normal(size=n)
    ar = np.zeros(n)
    for t in range(2, n):
        ar[t] = 0.6 * ar[t - 1] - 0.2 * ar[t - 2] + e[t]
    trend = np.cumsum(0.3 + 0.5 * g.normal(size=n))
    out: list[Case] = []
    for name, y, lags, difference in [
        ("ar", 5.0 + ar, [1, 2, 3], 0),
        ("ar-sparse-lags", 5.0 + ar, [1, 4], 0),
        ("trend-differenced", trend, [1, 2], 1),
    ]:
        ahead, resid = forecast(y, lags, difference, 6)
        out.append(
            case(
                f"lag/{name}",
                "lag",
                [y],
                {"forecast": ahead, "residuals": resid},
                rtol=1e-9,
                atol=1e-10,
                lags=lags,
                difference=difference,
                horizon=6,
            )
        )
    return out
