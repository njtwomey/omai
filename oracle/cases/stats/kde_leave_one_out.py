"""Leave-one-out kernel densities and the likelihood-chosen bandwidth factor, against scipy: each row's density is the
mean of multivariate normals centred on the other rows, and the factor is the maximiser of the summed log density found
by scipy's bounded scalar search."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

FloatArray = NDArray[np.float64]


def _leave_one_out(x: FloatArray, factor: float) -> FloatArray:
    covariance = np.atleast_2d(np.cov(x, rowvar=False)) * factor**2
    out = np.empty(x.shape[0])
    for i, row in enumerate(x):
        others = np.delete(x, i, axis=0)
        kernels = multivariate_normal(mean=np.zeros(x.shape[1]), cov=covariance).logpdf(row - others)
        out[i] = logsumexp(kernels) - np.log(x.shape[0] - 1)
    return out


def _best(x: FloatArray) -> float:
    n, d = x.shape
    scott = n ** (-1.0 / (d + 4))

    def negative(log_factor: float) -> float:
        return -float(np.sum(_leave_one_out(x, float(np.exp(log_factor)))))

    grid = np.linspace(np.log(scott / 10), np.log(scott * 10), 101)
    k = int(np.argmin([negative(float(v)) for v in grid]))
    found = minimize_scalar(negative, bounds=(grid[k - 1], grid[k + 1]), method="bounded", options={"xatol": 1e-9})
    return float(np.exp(found.x))


def cases() -> list[Case]:
    rng = np.random.default_rng(0)
    sets = {
        "one": np.asarray(rng.standard_normal((15, 1)), dtype=np.float64),
        "two": np.asarray(rng.standard_normal((25, 2)) @ np.array([[1.0, 0.0], [0.8, 0.5]]), dtype=np.float64),
        "three": np.asarray(rng.standard_normal((30, 3)) * np.array([1.0, 3.0, 0.2]), dtype=np.float64),
    }
    out: list[Case] = []
    for name, x in sets.items():
        out.append(
            case(
                f"densities/{name}",
                "densities",
                [x],
                {"log": _leave_one_out(x, 0.6)},
                rtol=1e-10,
                atol=1e-10,
                factor=0.6,
            )
        )
        out.append(
            case(f"factor/{name}", "factor", [x], {"factor": np.asarray([_best(x)])}, rtol=1e-3, atol=1e-3),
        )
    return out
