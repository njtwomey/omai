"""Gittins indices of Beta posteriors by the restart formulation of Katehakis and Veinott (1987), which shares nothing
with calibration by bisection: the index of a state is (1 - discount) times the value, from that state, of the process
in which every state may either carry on or start again from it. Value iteration over the posteriors reachable in a
fixed number of plays gives that value."""

import numpy as np
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def index(a: float, b: float, discount: float, horizon: int) -> float:
    """The index of Beta(a, b): the fixed point of "restart value = value of playing from (a, b)"."""
    # At depth n the states are (a + s, b + n - s) for s = 0..n.
    means = [(a + np.arange(n + 1)) / (a + b + n) for n in range(horizon + 1)]
    restart = a / (a + b) / (1.0 - discount)
    for _ in range(100_000):
        values = np.maximum(means[horizon] / (1.0 - discount), restart)
        play = values
        for n in range(horizon - 1, -1, -1):
            p = means[n]
            play = p * (1.0 + discount * values[1:]) + (1.0 - p) * discount * values[:-1]
            values = np.maximum(play, restart)
        found = float(play[0])
        if abs(found - restart) < 1e-12:
            return (1.0 - discount) * found
        restart = found
    raise RuntimeError("value iteration did not settle")


def cases() -> list[Case]:
    grids: list[tuple[str, float, int, list[tuple[float, float]]]] = [
        ("discount-0.9", 0.9, 120, [(float(a), float(b)) for a in range(1, 7) for b in range(1, 7)]),
        ("discount-0.5", 0.5, 60, [(float(a), float(b)) for a in range(1, 4) for b in range(1, 4)]),
        ("discount-0.95", 0.95, 200, [(float(a), float(b)) for a in range(1, 4) for b in range(1, 4)]),
        ("jeffreys-0.9", 0.9, 120, [(0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (4.5, 2.5)]),
    ]
    out: list[Case] = []
    for name, discount, horizon, states in grids:
        values = np.array([index(a, b, discount, horizon) for a, b in states])
        out.append(
            case(
                name,
                "gittinsIndex",
                [np.array([a for a, _ in states]), np.array([b for _, b in states])],
                values,
                discount=discount,
                horizon=horizon,
                rtol=0.0,
                atol=2e-6,
            )
        )
    return out
