"""The P-spline fit of Eilers and Marx from its definition, in numpy and scipy: the design matrix of B-splines on
equally spaced knots from scipy.interpolate.BSpline, the difference penalty from numpy, the penalised normal equations
solved densely, and the leverages, effective degrees of freedom and generalised cross-validation score read off the
smoother matrix. The smoothing parameter chosen by GCV is found by a dense scan refined with scipy's bounded
minimiser."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

Vector = NDArray[np.float64]


def _design(x: Vector, segments: int, degree: int, low: float, high: float) -> Vector:
    step = (high - low) / segments
    knots = low + (np.arange(segments + 2 * degree + 1) - degree) * step
    return np.asarray(BSpline.design_matrix(x, knots, degree).toarray(), dtype=np.float64)


def _penalty(width: int, order: int) -> Vector:
    difference = np.diff(np.eye(width), n=order, axis=0)
    return np.asarray(difference.T @ difference, dtype=np.float64)


def _fit(design: Vector, y: Vector, penalty: Vector, smoothing: float) -> dict[str, Vector]:
    n = y.size
    normal = design.T @ design + smoothing * penalty
    coefficients = np.linalg.solve(normal, design.T @ y)
    fitted = design @ coefficients
    leverage = np.einsum("ij,ji->i", design, np.linalg.solve(normal, design.T))
    rss = float(np.sum((y - fitted) ** 2))
    edf = float(np.sum(leverage))
    return {
        "coef": coefficients,
        "fitted": fitted,
        "leverage": leverage,
        "edf": np.asarray([edf]),
        "rss": np.asarray([rss]),
        "gcv": np.asarray([n * rss / (n - edf) ** 2]),
    }


def _score(design: Vector, y: Vector, penalty: Vector, log_smoothing: float) -> float:
    return float(_fit(design, y, penalty, float(np.exp(log_smoothing)))["gcv"][0])


def _best(design: Vector, y: Vector, penalty: Vector) -> float:
    grid = np.arange(-12.0, 12.0 + 1e-9, 0.01)
    scores = np.asarray([_score(design, y, penalty, float(g)) for g in grid])
    at = int(np.argmin(scores))
    found = minimize_scalar(
        lambda g: _score(design, y, penalty, float(g)),
        bounds=(float(grid[max(at - 1, 0)]), float(grid[min(at + 1, grid.size - 1)])),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(found.x)


def cases() -> list[Case]:
    g = rng(4177)
    x = np.sort(np.asarray(g.uniform(-1, 1, size=60), dtype=np.float64))
    y = np.sin(3 * x) + 0.25 * np.asarray(g.standard_normal(60), dtype=np.float64)
    out: list[Case] = []
    settings = [(15, 3, 2, 0.01), (15, 3, 2, 3.0), (15, 3, 2, 400.0), (8, 3, 1, 0.5), (10, 2, 2, 0.2)]
    for segments, degree, order, smoothing in settings:
        design = _design(x, segments, degree, -1.0, 1.0)
        answer = _fit(design, y, _penalty(design.shape[1], order), smoothing)
        name = f"fit/{segments}-{degree}-{order}-{smoothing}"
        out.append(
            case(
                name,
                "fit",
                [x, y],
                answer,
                rtol=1e-8,
                atol=1e-8,
                segments=segments,
                degree=degree,
                order=order,
                smoothing=smoothing,
            )
        )
    design = _design(x, 15, 3, -1.0, 1.0)
    penalty = _penalty(design.shape[1], 2)
    logs = np.linspace(-8, 8, 17)
    path = {
        "gcv": np.asarray([_score(design, y, penalty, float(v)) for v in logs]),
        "edf": np.asarray([_fit(design, y, penalty, float(np.exp(v)))["edf"][0] for v in logs]),
    }
    out.append(case("path", "path", [x, y, logs], path, rtol=1e-8, atol=1e-8, segments=15))
    best = _best(design, y, penalty)
    chosen = _fit(design, y, penalty, float(np.exp(best)))
    answer = {"logLambda": np.asarray([best]), "gcv": chosen["gcv"], "edf": chosen["edf"]}
    out.append(case("gcv", "gcv", [x, y], answer, rtol=1e-4, atol=1e-4, segments=15))
    return out
