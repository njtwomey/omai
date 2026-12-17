"""The trend, season and holiday model against SciPy: the same negative log posterior, built here from its definition
with each change of slope split into two non-negative parts, minimised by SLSQP with its exact gradient."""

from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.optimize import minimize

REFERENCE: dict[str, str] = {"scipy": version("scipy"), "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Spec:
    """What the model is made of."""

    changepoints: int = 10
    scale: float = 0.05
    period: int = 0
    order: int = 0
    holidays: tuple[int, ...] = ()
    window: tuple[int, int] = (0, 0)
    multiplicative: bool = False


@dataclass(frozen=True)
class Design:
    """The columns over the fitted steps and those that follow."""

    line: Vec
    season: Vec
    holiday: Vec


def design(spec: Spec, n: int, steps: int) -> Design:
    t = np.arange(steps)
    s = t / (n - 1)
    history = int(np.floor(n * 0.8))
    count = min(spec.changepoints, history - 1)
    places = np.unique(np.floor(np.arange(1, count + 1) * (history - 1) / count + 0.5).astype(int))
    line = np.column_stack([np.ones(steps), s] + [np.maximum(0, s - c / (n - 1)) for c in places])
    waves = [wave(2 * np.pi * k * t / spec.period) for wave in (np.cos, np.sin) for k in range(1, spec.order + 1)]
    season = np.column_stack(waves) if waves else np.zeros((steps, 0))
    offsets = range(spec.window[0], spec.window[1] + 1) if spec.holidays else range(0)
    columns = [np.isin(t, [d + offset for d in spec.holidays]).astype(float) for offset in offsets]
    holiday = np.column_stack(columns) if columns else np.zeros((steps, 0))
    return Design(np.asarray(line), season, holiday)


def parts(spec: Spec, columns: Design, theta: Vec) -> tuple[Vec, Vec, Vec]:
    """The trend, the sum of season and holidays, and the fitted values."""
    a = columns.line.shape[1]
    b = a + columns.season.shape[1]
    trend = columns.line @ theta[:a]
    other = columns.season @ theta[a:b] + columns.holiday @ theta[b:]
    return trend, other, trend * (1 + other) if spec.multiplicative else trend + other


def solve(spec: Spec, y: Vec) -> tuple[Vec, float, float]:
    """The most probable parameters of the series scaled to 1, its noise and its scale."""
    n = len(y)
    scale = float(np.abs(y).max())
    z = y / scale
    columns = design(spec, n, n)
    changes = columns.line.shape[1] - 2
    p = columns.line.shape[1] + columns.season.shape[1] + columns.holiday.shape[1]
    weight = 1 / (spec.scale * n)
    a = columns.line.shape[1]
    b = a + columns.season.shape[1]

    def objective(v: Vec) -> tuple[float, Vec]:
        theta = v[:p].copy()
        theta[2 : 2 + changes] -= v[p + 1 :]
        sigma = 1e-4 + np.exp(v[p])
        trend, other, fitted = parts(spec, columns, theta)
        error = fitted - z
        squares = float(error @ error)
        by_trend = error * (1 + other) if spec.multiplicative else error
        by_other = error * trend if spec.multiplicative else error
        gradient = np.concatenate(
            [columns.line.T @ by_trend, columns.season.T @ by_other, columns.holiday.T @ by_other]
        ) / (sigma * sigma)
        gradient[:2] += theta[:2] / 25
        gradient[a:] += theta[a:] / 100
        value = n * np.log(sigma) + squares / (2 * sigma**2) + sigma**2 / 0.5
        value += (theta[:2] ** 2).sum() / 50 + (theta[a:] ** 2).sum() / 200
        out = np.zeros_like(v)
        out[:p] = gradient / n
        out[p] = (n / sigma - squares / sigma**3 + sigma / 0.25) * (sigma - 1e-4) / n
        out[2 : 2 + changes] += weight
        out[p + 1 :] = -gradient[2 : 2 + changes] / n + weight
        return float(value / n + weight * (v[2 : 2 + changes].sum() + v[p + 1 :].sum())), out

    assert b <= p
    start = np.zeros(p + 1 + changes)
    slope, offset = np.polyfit(columns.line[:, 1], z, 1)
    start[0], start[1] = offset, slope
    start[p] = np.log(np.std(z - offset - slope * columns.line[:, 1]))
    bounds = [(0.0, None) if 2 <= i < 2 + changes or i > p else (None, None) for i in range(len(start))]
    found = minimize(
        objective, start, jac=True, method="SLSQP", bounds=bounds, options={"ftol": 1e-15, "maxiter": 3000}
    )
    assert found.success, found.message
    theta = np.asarray(found.x[:p], dtype=np.float64)
    theta[2 : 2 + changes] -= found.x[p + 1 :]
    return theta, float(1e-4 + np.exp(found.x[p])), scale


def outputs(spec: Spec, y: Vec, steps: int) -> Vec:
    """The slope, the noise, the changes of slope, the holiday effects and the fitted and forecast values."""
    n = len(y)
    theta, sigma, scale = solve(spec, y)
    columns = design(spec, n, n + steps)
    changes = columns.line.shape[1] - 2
    fitted = parts(spec, columns, theta)[2]
    holidays = theta[len(theta) - columns.holiday.shape[1] :] * (1 if spec.multiplicative else scale)
    return np.concatenate(
        [
            [theta[1] * scale / (n - 1), sigma * scale],
            theta[2 : 2 + changes] * scale / (n - 1),
            holidays,
            fitted * scale,
        ]
    )


def cases() -> list[Case]:
    g = rng(173)
    out: list[Case] = []
    steps = 6
    t = np.arange(96)
    bend = 20 + 0.2 * t - 0.35 * np.maximum(0, t - 50)
    season = 4 * np.sin(2 * np.pi * t / 12) + 1.5 * np.cos(4 * np.pi * t / 12)
    fairs = (15, 44, 71, 98)
    table: list[tuple[str, Vec, Spec]] = [
        ("bend", np.asarray(bend + g.normal(0, 0.5, 96)), Spec(changepoints=8)),
        ("season", np.asarray(bend + season + g.normal(0, 0.5, 96)), Spec(period=12, order=3)),
        (
            "holidays",
            np.asarray(bend + season + 6 * np.isin(t, fairs) + 3 * np.isin(t - 1, fairs) + g.normal(0, 0.5, 96)),
            Spec(period=12, order=2, holidays=fairs, window=(0, 1)),
        ),
        (
            "ratios",
            np.asarray((20 + 0.3 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) + g.normal(0, 0.5, 96)),
            Spec(changepoints=5, period=12, order=2, multiplicative=True),
        ),
    ]
    for name, y, spec in table:
        out.append(
            case(
                f"decomposable/{name}",
                "decomposable",
                [y],
                outputs(spec, y, steps),
                rtol=1e-4,
                atol=1e-3,
                changepoints=spec.changepoints,
                period=spec.period,
                order=spec.order,
                holidays=list(spec.holidays),
                window=list(spec.window),
                multiplicative=spec.multiplicative,
                steps=steps,
            )
        )
    return out
