"""The two budget models of the tuning chapter in numpy and scipy.

The expected best of b draws from a pool of scores, by enumerating every one of the N**b ordered draws with replacement,
and the power law a + b t**-c through a learning curve, by the Levenberg-Marquardt least squares of scipy started from the
best point of a dense grid of rates.
"""

import itertools

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.optimize import least_squares

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

Vector = NDArray[np.float64]


def _expected_best(scores: Vector, budget: int, lowest: bool) -> float:
    """The mean of the best of every ordered draw of the given size, with replacement."""
    draws = np.asarray(list(itertools.product(scores, repeat=budget)), dtype=np.float64)
    best = draws.min(axis=1) if lowest else draws.max(axis=1)
    return float(best.mean())


def _line(t: Vector, y: Vector, rate: float) -> tuple[float, float, float]:
    """The intercept, slope and residual sum of squares of y on t**-rate by ordinary least squares."""
    design = np.column_stack([np.ones_like(t), t**-rate])
    solution, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ solution
    return float(solution[0]), float(solution[1]), float(residual @ residual)


def _power_law(t: Vector, y: Vector) -> Vector:
    grid = np.exp(np.linspace(np.log(1e-3), np.log(10.0), 2001))
    rss = np.asarray([_line(t, y, float(c))[2] for c in grid])
    start = float(grid[int(np.argmin(rss))])
    a0, b0, _ = _line(t, y, start)

    def residual(parameters: Vector) -> Vector:
        a, b, c = (float(v) for v in parameters)
        return np.asarray(a + b * t**-c - y, dtype=np.float64)

    found = least_squares(
        residual, np.asarray([a0, b0, start]), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000
    )
    solution = np.asarray(found.x, dtype=np.float64)
    final = residual(solution)
    return np.asarray([solution[0], solution[1], solution[2], float(final @ final)])


def cases() -> list[Case]:
    g = rng(6091)
    out: list[Case] = []
    for index in range(6):
        scores = np.asarray(g.uniform(0, 1, size=7), dtype=np.float64)
        budgets = [1, 2, 3, 4, 5]
        for lowest in (False, True):
            answer = np.asarray([_expected_best(scores, b, lowest) for b in budgets])
            name = f"expected-{'min' if lowest else 'max'}/{index}"
            out.append(
                case(
                    name,
                    "expectedBest",
                    [scores, np.asarray(budgets, dtype=np.float64)],
                    {"value": answer},
                    rtol=1e-12,
                    atol=1e-12,
                    lowest=lowest,
                )
            )
    t = np.asarray([1, 2, 3, 4, 6, 8, 12, 16, 24, 32], dtype=np.float64)
    truths = [(0.2, 1.5, 0.7), (0.05, 0.9, 0.3), (1.0, 3.0, 1.2), (0.0, 2.0, 0.5)]
    for index, (a, b, c) in enumerate(truths):
        noise = 0.01 * np.asarray(g.standard_normal(t.size), dtype=np.float64)
        y = a + b * t**-c + noise
        out.append(case(f"power-law/{index}", "powerLaw", [t, y], {"fit": _power_law(t, y)}, rtol=1e-6, atol=1e-8))
    return out
