"""Stable laws (dists/continuous/stable.ts) against scipy.stats.levy_stable, parameterisation S1.

The cases are few: scipy integrates for every point and inverts numerically for every quantile.
"""

import numpy as np
import scipy
from omai_oracle.distributions import method_case
from omai_oracle.fixture import Case
from scipy import stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}

# alpha, beta, loc, scale. The (1.0, 0.6, 1.5, 2.5) row checks the location shift of S1 at alpha 1.
SETTINGS: tuple[tuple[float, float, float, float], ...] = (
    (1.5, 0.0, 0.0, 1.0),
    (1.7, 0.5, 1.5, 2.5),
    (1.2, -0.9, 0.0, 1.0),
    (0.8, -0.3, 1.5, 2.5),
    (0.5, 1.0, 0.0, 1.0),
    (1.0, 0.0, 0.0, 1.0),
    (1.0, 0.6, 1.5, 2.5),
    (2.0, 0.0, 1.5, 2.5),
)

# The rows whose quantiles are checked: scipy's quantile ignores the shift at alpha 1 unless scale is 1.
QUANTILES: tuple[tuple[float, float, float, float], ...] = ((1.7, 0.3, 0.0, 1.0), (1.0, 0.6, 0.0, 1.0))


def cases() -> list[Case]:
    x = np.array([-5.0, -1.0, 0.0, 0.7, 8.0])
    out: list[Case] = []
    for i, setting in enumerate(SETTINGS):
        alpha, beta, loc, scale = setting
        params = [np.array([v]) for v in setting]
        frozen = stats.levy_stable(alpha, beta, loc=loc, scale=scale)
        at = loc + scale * x
        label = f"levyStable/{i}"
        # scipy's piecewise method is accurate to about 1e-9 away from the ends of a skewed support.
        out += [
            # The log of scipy's pdf: its logpdf forgets the location shift of S1 at alpha 1.
            method_case(label, "levyStable", "logProb", params, at, np.log(frozen.pdf(at)), rtol=1e-7, atol=1e-9),
            method_case(label, "levyStable", "cdf", params, at, frozen.cdf(at), rtol=1e-7, atol=1e-9),
        ]
    q = np.array([0.1, 0.9])
    for i, setting in enumerate(QUANTILES):
        params = [np.array([v]) for v in setting]
        value = stats.levy_stable(setting[0], setting[1]).ppf(q)
        out.append(method_case(f"levyStable/quantile{i}", "levyStable", "ppf", params, q, value, rtol=1e-6, atol=1e-6))
    return out
