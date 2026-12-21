"""The kernel density detector against scipy's gaussian_kde at a fixed bandwidth factor (the kernel covariance is the
data covariance times the factor squared): the log density of new rows, and the score of each training row, minus its
log density under the kernels of the other rows, (n p(x_i) - K(0)) / (n - 1)."""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.stats import gaussian_kde

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}


def cases() -> list[Case]:
    g = rng(1956)
    x = np.vstack([g.normal(size=(30, 2)), 0.5 * g.normal(size=(20, 2)) + np.array([4.0, 4.0])])
    q = 3.0 * g.normal(size=(8, 2))
    n = x.shape[0]
    out: list[Case] = []
    for factor in [0.3, 0.6]:
        kde = gaussian_kde(x.T, bw_method=factor)
        own = 1.0 / np.sqrt(np.linalg.det(2.0 * np.pi * kde.covariance))
        loo = np.log((n * kde.pdf(x.T) - own) / (n - 1))
        out.append(
            case(
                f"kde/{factor:g}",
                "kde",
                [x, q],
                {"logDensity": kde.logpdf(q.T), "trainingScores": -loo},
                rtol=1e-10,
                atol=1e-10,
                factor=factor,
            )
        )
    return out
