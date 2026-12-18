"""The wavelet regression basis from its definition: PyWavelets' inverse transform of unit coefficient vectors, with a
finer grid of zero details for a smooth wavelet."""

import numpy as np
import pywt
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__, "pywt": pywt.__version__}


def _wavelet(x: NDArray[np.float64], name: str, level: int, finer: int) -> dict[str, NDArray[np.float64]]:
    k = 2**level
    sizes = [1] + [2**s for s in range(level)]
    cells = k * 2**finer
    table = np.zeros((cells, k))
    for j in range(k):
        unit = np.zeros(k)
        unit[j] = 1.0
        parts = [np.asarray(p, dtype=np.float64) for p in np.split(unit, np.cumsum(sizes)[:-1])]
        parts += [np.zeros(2**s) for s in range(level, level + finer)]
        table[:, j] = pywt.waverec(parts, name, mode="periodization") * np.sqrt(2.0**finer)
    cell = np.clip(np.floor(x * cells), 0, cells - 1).astype(np.int64)
    return {"X": table[cell]}


def cases() -> list[Case]:
    g = rng(6131)
    x = np.sort(np.asarray(g.uniform(size=25), dtype=np.float64))
    out: list[Case] = []
    for name, level, finer in [("haar", 3, 0), ("haar", 5, 0), ("db2", 3, 6), ("sym4", 4, 6)]:
        answer = _wavelet(x, name, level, finer)
        out.append(case(f"wavelet/{name}/{level}", "wavelet", [x], answer, wavelet=name, level=level))
    return out
