"""The Gittins index against an independent solution of the same stopping problem: numpy's backward recursion over the
posteriors, with scipy's Brent root finder on the retirement rate."""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from scipy.optimize import brentq

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}


def _index(a: float, b: float, discount: float, horizon: int) -> float:
    def advantage(rate: float) -> float:
        retired = rate / (1 - discount)
        successes = np.arange(horizon + 1, dtype=np.float64)
        value = np.asarray(np.maximum((a + successes) / (a + b + horizon), rate) / (1 - discount), dtype=np.float64)
        for depth in range(horizon - 1, -1, -1):
            p = (a + np.arange(depth + 1)) / (a + b + depth)
            on = p * (1 + discount * value[1 : depth + 2]) + (1 - p) * discount * value[: depth + 1]
            if depth == 0:
                return float(on[0] - retired)
            value = np.asarray(np.maximum(retired, on), dtype=np.float64)
        return 0.0

    return float(brentq(advantage, a / (a + b), 1.0, xtol=1e-10))


def cases() -> list[Case]:
    out: list[Case] = []
    for discount, horizon in [(0.5, 20), (0.9, 132), (0.99, 800)]:
        for a, b in [(1.0, 1.0), (2.0, 5.0), (7.0, 3.0), (0.5, 0.5)]:
            out.append(
                case(
                    f"discount={discount:g}/{a:g},{b:g}",
                    "index",
                    [],
                    {"index": np.asarray([_index(a, b, discount, horizon)])},
                    rtol=1e-6,
                    atol=1e-6,
                    a=a,
                    b=b,
                    discount=discount,
                    horizon=horizon,
                )
            )
    return out
