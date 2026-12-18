"""The heat equation on an irregular mesh as message passing, in numpy.

The message weights come from differences of the nodes, and the rollout is the explicit Euler loop with the step the
library takes (the largest below 0.4 / (D max w) that divides the time between frames evenly) written as plain loops
over the nodes.
"""

import math

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

Vector = NDArray[np.float64]


def _weights(x: Vector, kind: str) -> tuple[Vector, Vector]:
    n = x.size
    left = np.zeros(n)
    right = np.zeros(n)
    mean = (x[-1] - x[0]) / (n - 1)
    for i in range(1, n - 1):
        hl = x[i] - x[i - 1]
        hr = x[i + 1] - x[i]
        left[i] = 2 / (hl * (hl + hr)) if kind == "geometric" else 1 / mean**2
        right[i] = 2 / (hr * (hl + hr)) if kind == "geometric" else 1 / mean**2
    return left, right


def _rollout(x: Vector, u0: Vector, diffusivity: float, time: float, frames: int, kind: str) -> tuple[Vector, int]:
    n = x.size
    left, right = _weights(x, kind)
    gap = time / (frames - 1)
    per_frame = max(1, math.ceil(gap / (0.4 / (diffusivity * float(np.max(left + right))))))
    dt = gap / per_frame
    u = u0.copy()
    u[0] = 0.0
    u[-1] = 0.0
    states = [u.copy()]
    for _ in range(1, frames):
        for _ in range(per_frame):
            update = np.zeros(n)
            for i in range(1, n - 1):
                update[i] = left[i] * (u[i - 1] - u[i]) + right[i] * (u[i + 1] - u[i])
            u = u + dt * diffusivity * update
        states.append(u.copy())
    return np.asarray(states), per_frame * (frames - 1)


def cases() -> list[Case]:
    g = rng(2203)
    out: list[Case] = []
    x = np.sort(np.concatenate([[0.0, 1.0], np.asarray(g.uniform(0.02, 0.98, size=14), dtype=np.float64)]))
    for kind in ("geometric", "uniform"):
        left, right = _weights(x, kind)
        answer = {"left": left, "right": right}
        out.append(case(f"weights/{kind}", "weights", [x], answer, rtol=1e-12, atol=1e-12, kind=kind))
        u0 = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)
        states, steps = _rollout(x, u0, 0.05, 0.4, 5, kind)
        out.append(
            case(
                f"rollout/{kind}",
                "rollout",
                [x, u0],
                {"states": states, "steps": np.asarray([float(steps)])},
                rtol=1e-9,
                atol=1e-10,
                kind=kind,
                diffusivity=0.05,
                time=0.4,
                frames=5,
            )
        )
    return out
