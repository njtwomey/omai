"""The robust linear model by M-estimation against statsmodels' RLM: iteratively reweighted least squares from the
least-squares fit, the MAD scale updated at each step, for Huber's, Tukey's biweight, Hampel's and Andrews' norms at
statsmodels' default constants, on two features with a tenth of the rows shifted. Coefficients, intercept, scale and the
robust weight of each row."""

import numpy as np
import statsmodels
import statsmodels.api as sm
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.robust import norms

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def cases() -> list[Case]:
    g = rng(1964)
    n = 60
    x = g.normal(size=(n, 2))
    y = 1.5 + x @ np.array([2.0, -1.0]) + 0.5 * g.normal(size=n)
    y[:6] += 8.0
    out: list[Case] = []
    settings: list[tuple[str, norms.RobustNorm]] = [
        ("huber", norms.HuberT()),
        ("tukey", norms.TukeyBiweight()),
        ("hampel", norms.Hampel()),
        ("andrews", norms.AndrewWave()),
    ]
    for name, norm in settings:
        fit = sm.RLM(y, sm.add_constant(x), M=norm).fit(tol=1e-14, maxiter=1000)
        params = np.asarray(fit.params, dtype=np.float64)
        out.append(
            case(
                f"rlm/{name}",
                "rlm",
                [x, y],
                {
                    "coef": params[1:],
                    "intercept": np.asarray(params[0]),
                    "scale": np.asarray(float(fit.scale)),
                    "weights": np.asarray(fit.weights, dtype=np.float64),
                },
                rtol=1e-6,
                atol=1e-8,
                norm=name,
            )
        )
    return out
