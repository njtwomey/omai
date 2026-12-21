"""The S and MM estimators of regression against statsmodels: Tukey's biweight with breakdown 0.5 for the S estimate,
which minimises an M-scale of the residuals, and an M-step of 95% efficiency at normal errors started from it with its
scale held fixed. The S reference is the minimum of statsmodels' MScale of the residuals, found by scipy's Nelder-Mead
from the estimate of RLMDetS (its deterministic starts); the scale's constant b is half the largest value of the
biweight's rho, as the definition has it (statsmodels' own tuning table rounds it to 0.1996, and its RLM-based S
iteration stops at a point whose M-scale is not the least), and the scale is solved to a relative 1e-14 (MScale's
default stops at 1e-6). The MM reference is statsmodels' RLM with the biweight
constant of RLMDetSMM, from the S estimate with the scale fixed. A fifth of the rows are shifted far off the plane."""

from typing import Any

import numpy as np
import statsmodels
import statsmodels.api as sm
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.optimize import minimize
from statsmodels.robust import norms, scale
from statsmodels.robust.resistant_linear_model import RLMDetS, RLMDetSMM

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def cases() -> list[Case]:
    g = rng(1987)
    n = 60
    x = g.normal(size=(n, 2))
    y = 1.0 + x @ np.array([2.0, -1.5]) + 0.4 * g.normal(size=n)
    y[:12] += 10.0 + g.normal(size=12)
    exog = sm.add_constant(x)
    start: Any = RLMDetS(y, exog, breakdown_point=0.5).fit(h=n // 2 + 1, maxiter=1000)
    tuning: Any = norms.TukeyBiweight().get_tuning(bp=0.5)
    c = float(tuning[0])
    biweight: Any = norms.TukeyBiweight(c=c)
    mscale: Any = scale.MScale(biweight, 0.5 * float(biweight.rho(np.array([1e6]))[0]))

    def objective(p: FloatArray) -> float:
        # MScale stops at a relative change of 1e-6 by default; the reference needs the scale to the last digits.
        return float(mscale.fit(y - exog @ p, maxiter=100_000, rtol=1e-14, atol=1e-15))

    found = minimize(
        objective,
        np.asarray(start.params, dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 100_000, "maxfev": 100_000},
    )
    s_params = np.asarray(found.x, dtype=np.float64)
    s_scale = float(found.fun)
    c_mm = float(RLMDetSMM(y, exog, efficiency=0.95).norm_mean.c)
    mm: Any = sm.RLM(y, exog, M=norms.TukeyBiweight(c=c_mm)).fit(
        start_params=s_params,
        scale_est=mscale,
        update_scale=False,
        start_scale=s_scale,
        conv="coefs",
        tol=1e-13,
        maxiter=10_000,
    )
    mm_params = np.asarray(mm.params, dtype=np.float64)
    return [
        case(
            "s/biweight",
            "s",
            [x, y],
            {"coef": s_params[1:], "intercept": np.asarray(s_params[0]), "scale": np.asarray(s_scale)},
            rtol=1e-6,
            atol=1e-8,
        ),
        case(
            "mm/biweight",
            "mm",
            [x, y],
            {"coef": mm_params[1:], "intercept": np.asarray(mm_params[0]), "scale": np.asarray(s_scale)},
            rtol=1e-6,
            atol=1e-8,
            c=c_mm,
        ),
    ]
