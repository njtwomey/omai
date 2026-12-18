"""Lifetime and amplitude laws (dists/continuous/lifetime.ts) against scipy.stats."""

import numpy as np
import scipy
from omai_oracle.distributions import distribution_cases
from omai_oracle.fixture import Case
from scipy import stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}

# Family, scipy distribution, shape settings. Each is tried with loc and scale (0, 1) and (1.5, 2.5).
FAMILIES: tuple[tuple[str, stats.rv_continuous, tuple[tuple[float, ...], ...]], ...] = (
    ("rayleigh", stats.rayleigh, ((),)),
    ("maxwell", stats.maxwell, ((),)),
    ("chi", stats.chi, ((1.5,), (5.0,))),
    ("nakagami", stats.nakagami, ((0.7,), (3.0,))),
    ("rice", stats.rice, ((0.5,), (3.0,))),
    ("generalisedGamma", stats.gengamma, ((2.0, 1.5), (3.0, -2.0), (0.8, 0.6))),
    ("gompertz", stats.gompertz, ((0.3,), (2.5,))),
    ("burr", stats.burr, ((3.5, 0.8), (6.0, 2.0))),
    ("burr12", stats.burr12, ((3.5, 0.8), (6.0, 2.0))),
    ("logLogistic", stats.fisk, ((3.0,), (5.5,))),
    ("lomax", stats.lomax, ((2.5,), (6.0,))),
    ("powerLaw", stats.powerlaw, ((0.6,), (3.0,))),
)


def cases() -> list[Case]:
    levels = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    q = np.array([0.001, 0.05, 0.3, 0.77, 0.95, 0.999])
    out: list[Case] = []
    for family, dist, settings in FAMILIES:
        for i, shapes in enumerate(settings):
            for j, (loc, scale) in enumerate([(0.0, 1.0), (1.5, 2.5)]):
                # Arrays of shape [1], so that the moments have the shape the library gives them.
                params = [np.array([v]) for v in (*shapes, loc, scale)]
                frozen = dist(*params)
                x = np.concatenate([[loc - 0.5], frozen.ppf(levels)])
                out += distribution_cases(
                    f"{family}/{i}{j}",
                    family,
                    params,
                    frozen,
                    x,
                    q,
                    # scipy takes several of these entropies by adaptive quadrature, and the survival side of some
                    # through 1 - cdf.
                    tolerances={"entropy": 1e-7, "logSf": 1e-9, "variance": 1e-8},
                )
    return out
