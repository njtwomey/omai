"""Croston's method, the Syntetos-Boylan approximation and Teunter, Syntetos and Babai's method from their recursions
(no installed library implements them): the smoothed size of a demand, the smoothed interval between demands (or the
smoothed probability of a demand, for TSB), the forecast per period after the series, and the forecast of each period
from the ones before it. The smoothing starts at the first demand, with the number of periods up to it as the first
interval; TSB's probability starts at whether the first period had a demand."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


def smooth(y: Vec, method: str, alpha: float, beta: float) -> dict[str, object]:
    """The recursions, a value at a time."""
    size = 0.0
    interval = 0.0
    probability = 0.0
    since = 0
    demands = 0
    after: list[float] = []
    for t, value in enumerate(y):
        occurred = value > 0
        since += 1
        if occurred:
            size = float(value) if demands == 0 else size + alpha * (float(value) - size)
        if method == "tsb":
            probability = float(occurred) if t == 0 else probability + beta * (float(occurred) - probability)
        elif occurred:
            interval = float(since) if demands == 0 else interval + beta * (since - interval)
        if occurred:
            demands += 1
            since = 0
        bias = 1 - beta / 2 if method == "sba" else 1.0
        if demands == 0:
            after.append(0.0)
        elif method == "tsb":
            after.append(probability * size)
        else:
            after.append(bias * size / interval)
    # The single numbers as one-element arrays, as the fixtures hold them.
    return {
        "size": np.asarray([size]),
        "interval": np.asarray([interval]),
        "probability": np.asarray([probability]),
        "rate": np.asarray([after[-1]]),
        "fitted": np.asarray([0.0, *after[:-1]]),
    }


def cases() -> list[Case]:
    g = rng(29)
    n = 60
    # Demands in about one period in four, of sizes 1 to 9, after a first run of zeros.
    y = np.where(g.uniform(size=n) < 0.25, g.integers(1, 10, size=n), 0).astype(np.float64)
    y[:3] = 0.0
    out: list[Case] = []
    for method, alpha, beta in [("croston", 0.1, 0.1), ("sba", 0.2, 0.15), ("tsb", 0.3, 0.1)]:
        out.append(
            case(
                method,
                "intermittent",
                [y],
                smooth(y, method, alpha, beta),
                rtol=1e-12,
                atol=1e-12,
                method=method,
                alpha=alpha,
                beta=beta,
            )
        )
    return out
