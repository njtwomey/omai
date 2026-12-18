"""The statistics of a LOESS fit from their definitions, in numpy: every local polynomial is a weighted least squares on
the nearest floor(span n) observations with tricube weights (and, for the symmetric family, bisquare robustness weights
from the residuals of the pass before), the smoother matrix is stacked from their rows, and the trace, tr(L'L),
one.delta, two.delta, AICc and GCV are read from it."""

import numpy as np
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}

Vector = NDArray[np.float64]


def _hat(x: Vector, robust: Vector, span: float, degree: int) -> Vector:
    n = x.size
    q = min(n, max(degree + 1, int(np.floor(n * span))))
    rows = np.zeros((n, n))
    for i, x0 in enumerate(x):
        distance = np.abs(x - x0)
        width = np.sort(distance)[q - 1] * max(1.0, span)
        u = distance / width
        weights = np.where(u < 1, (1 - u**3) ** 3, 0.0) * robust
        design = np.vander((x - x0) / width, degree + 1, increasing=True)
        root = np.sqrt(weights)
        rows[i] = np.linalg.pinv(design * root[:, None])[0] * root
    return rows


def _fit(x: Vector, y: Vector, span: float, degree: int, passes: int) -> tuple[Vector, Vector]:
    robust = np.ones_like(x)
    hat = _hat(x, robust, span, degree)
    for _ in range(passes):
        residual = np.abs(y - hat @ y)
        u = residual / (6 * np.median(residual))
        robust = np.where(u < 1, (1 - u**2) ** 2, 0.0)
        hat = _hat(x, robust, span, degree)
    return hat, robust


def _statistics(x: Vector, y: Vector, span: float, degree: int, passes: int) -> dict[str, Vector]:
    hat, robust = _fit(x, y, span, degree, passes)
    rest = np.eye(x.size) - hat
    gram = rest.T @ rest
    fitted = hat @ y
    one_delta = float(np.trace(gram))
    return {
        "fitted": fitted,
        "hat": hat,
        "robustness": robust,
        "traceL": np.asarray([np.trace(hat)]),
        "enp": np.asarray([np.sum(hat**2)]),
        "oneDelta": np.asarray([one_delta]),
        "twoDelta": np.asarray([np.trace(gram @ gram)]),
        "residualScale": np.asarray([np.sqrt(np.sum((y - fitted) ** 2) / one_delta)]),
    }


def _span(x: Vector, y: Vector, spans: Vector, degree: int, gcv: bool) -> dict[str, Vector]:
    n = x.size
    scores = []
    traces = []
    for span in spans:
        hat, _ = _fit(x, y, float(span), degree, 0)
        trace = float(np.trace(hat))
        mean = float(np.mean((y - hat @ y) ** 2))
        aicc = np.log(mean) + 1 + 2 * (trace + 1) / (n - trace - 2)
        scores.append(mean / (1 - trace / n) ** 2 if gcv else aicc)
        traces.append(trace)
    return {
        "span": np.asarray([spans[int(np.argmin(scores))]]),
        "scores": np.asarray(scores),
        "traceL": np.asarray(traces),
    }


def cases() -> list[Case]:
    g = rng(6141)
    x = np.sort(np.asarray(g.uniform(0, 3, size=30), dtype=np.float64))
    y = np.sin(2 * x) + 0.3 * np.asarray(g.standard_normal(30), dtype=np.float64)
    y[7] += 4.0
    out: list[Case] = []
    for span, degree, passes in [(0.75, 2, 0), (0.4, 1, 0), (0.6, 2, 4), (1.5, 1, 0), (0.5, 0, 2)]:
        answer = _statistics(x, y, span, degree, passes)
        name = f"fit/{span}-{degree}-{passes}"
        out.append(case(name, "fit", [x, y], answer, rtol=1e-8, atol=1e-8, span=span, degree=degree, passes=passes))
    spans = np.asarray([0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    for gcv in [False, True]:
        answer = _span(x, y, spans, 2, gcv)
        name = f"span/{'gcv' if gcv else 'aicc'}"
        out.append(case(name, "span", [x, y, spans], answer, rtol=1e-8, atol=1e-8, gcv=gcv))
    return out
