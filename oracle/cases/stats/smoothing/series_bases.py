"""The Fourier regression basis from its definition, in numpy's sines and cosines."""

import numpy as np
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def _fourier(x: NDArray[np.float64], period: float, harmonics: int) -> dict[str, NDArray[np.float64]]:
    columns = [np.ones_like(x)]
    weights = [0.0]
    for k in range(1, harmonics + 1):
        omega = 2.0 * np.pi * k / period
        columns += [np.sin(omega * x), np.cos(omega * x)]
        weights += [omega**4, omega**4]
    return {"X": np.stack(columns, axis=1), "penalty": np.diag(np.asarray(weights, dtype=np.float64))}


def cases() -> list[Case]:
    g = rng(6131)
    x = np.sort(np.asarray(g.uniform(size=25), dtype=np.float64))
    out: list[Case] = []
    for period, harmonics in [(1.0, 3), (2.5, 1)]:
        answer = _fourier(x, period, harmonics)
        out.append(case(f"fourier/{period}", "fourier", [x], answer, period=period, harmonics=harmonics))
    return out
