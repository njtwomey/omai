"""The two formulas of deep embedded clustering (Xie, Girshick and Farhadi 2016) in numpy: the Student-t soft assignment
with scipy's squared distances, and the sharpened target."""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.spatial.distance import cdist

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}


def _assignments(z: NDArray[np.float64], centres: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    squared = np.asarray(cdist(z, centres, "sqeuclidean"), dtype=np.float64)
    kernel = (1.0 + squared / alpha) ** (-(alpha + 1.0) / 2.0)
    return np.asarray(kernel / kernel.sum(axis=1, keepdims=True), dtype=np.float64)


def _target(q: NDArray[np.float64], power: float, balance: bool) -> NDArray[np.float64]:
    weighted = q**power / q.sum(axis=0) if balance else q**power
    return np.asarray(weighted / weighted.sum(axis=1, keepdims=True), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(5209)
    z = np.asarray(g.normal(size=(20, 3)), dtype=np.float64)
    centres = np.asarray(g.normal(size=(4, 3)), dtype=np.float64)
    out: list[Case] = []
    for alpha in [1.0, 3.0]:
        q = _assignments(z, centres, alpha)
        out.append(case(f"assignments/{alpha}", "assignments", [z, centres], {"q": q}, alpha=alpha))
    q = _assignments(z, centres, 1.0)
    for power, balance in [(2.0, True), (2.0, False), (3.0, True)]:
        answer = {"p": _target(q, power, balance)}
        out.append(case(f"target/{power}/{balance}", "target", [q], answer, power=power, balance=balance))
    return out
