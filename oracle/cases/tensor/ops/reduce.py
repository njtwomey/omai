"""Reductions and scans against numpy and scipy."""

from typing import TypedDict

import numpy as np
import scipy.special as sp
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, uniform

REFERENCE: dict[str, str] = {"numpy": np.__version__}


class AxisParam(TypedDict, total=False):
    """The `axis` parameter, absent for a full reduction."""

    axis: int | list[int]


AXES: list[int | tuple[int, ...] | None] = [None, 0, -1, (0, 2)]


def cases() -> list[Case]:
    x = uniform(rng(400), (2, 3, 4))
    out: list[Case] = []
    for axis in AXES:
        label = "all" if axis is None else str(axis)
        params: AxisParam = {} if axis is None else {"axis": list(axis) if isinstance(axis, tuple) else axis}
        out.append(case(f"sum/{label}", "sum", [x], np.sum(x, axis=axis), **params))
        out.append(case(f"prod/{label}", "prod", [x], np.prod(x, axis=axis), **params))
        out.append(case(f"mean/{label}", "mean", [x], np.mean(x, axis=axis), **params))
        out.append(case(f"max/{label}", "max", [x], np.max(x, axis=axis), **params))
        out.append(case(f"min/{label}", "min", [x], np.min(x, axis=axis), **params))
        out.append(case(f"variance/{label}", "variance", [x], np.var(x, axis=axis), **params))
        out.append(case(f"variance-ddof1/{label}", "variance", [x], np.var(x, axis=axis, ddof=1), ddof=1, **params))
        out.append(case(f"std/{label}", "std", [x], np.std(x, axis=axis), **params))
        out.append(case(f"logsumexp/{label}", "logsumexp", [x], sp.logsumexp(x, axis=axis), **params))
    out.append(case("sum/keepDims", "sum", [x], np.sum(x, axis=1, keepdims=True), axis=1, keepDims=True))
    for axis in [0, 1, -1]:
        out.append(case(f"argmax/{axis}", "argmax", [x], np.argmax(x, axis=axis).astype(np.int32), axis=axis))
        out.append(case(f"argmin/{axis}", "argmin", [x], np.argmin(x, axis=axis).astype(np.int32), axis=axis))
        out.append(case(f"cumsum/{axis}", "cumsum", [x], np.cumsum(x, axis=axis), axis=axis))
        out.append(case(f"cumprod/{axis}", "cumprod", [x], np.cumprod(x, axis=axis), axis=axis))
        out.append(case(f"softmax/{axis}", "softmax", [x], sp.softmax(x, axis=axis), axis=axis))
        out.append(case(f"logSoftmax/{axis}", "logSoftmax", [x], sp.log_softmax(x, axis=axis), axis=axis))
    big = np.array([[1000.0, 1000.0, -1000.0], [-np.inf, -np.inf, -np.inf]])
    out.append(case("logsumexp/extremes", "logsumexp", [big], sp.logsumexp(big, axis=1), axis=1))
    v = uniform(rng(401), (6,))
    ords: list[float] = [1, 2, 3, np.inf, -np.inf]
    for ord_ in ords:
        out.append(case(f"norm/{ord_}", "norm", [v], np.linalg.norm(v, ord=ord_), ord=float(ord_)))
    out.extend(long_axis_cases())
    return out


def long_axis_cases() -> list[Case]:
    """Sums over axes longer than numpy's block of 128, where numpy adds in blocked pairwise order.

    numpy's `add.reduce` along a contiguous axis (pairwise_sum in loops_utils.h.src) and the engine's tensor `sum`
    add in the same order, so `sum`, `mean`, `variance` and `std` over them are the same bits: their tolerances are 0.
    A sum down a column of a C-ordered array (axis 0) adds the rows in order, which the engine does too. The data with a
    wide range of magnitudes makes any other order of the additions show in the last bits. `logsumexp` (scipy sums the
    exponentials in the same order, but the exponential of numpy and of the engine are not the same function) and `norm`
    (numpy takes a BLAS dot) stay at the default tolerance.
    """
    g = rng(404)
    arrays: list[tuple[str, FloatArray, int | None]] = [
        ("unit-rows", uniform(rng(402), (3, 1000), 0.0, 1.0), -1),
        ("long-rows", uniform(rng(403), (2, 4097), -1.0, 1.0), -1),
        ("wide-rows", g.choice([-1.0, 1.0], size=(2, 1000)) * 10.0 ** g.uniform(0, 8, size=(2, 1000)), -1),
        ("columns", uniform(rng(405), (1000, 3), 0.0, 1.0), 0),
        ("all", uniform(rng(406), (40, 50), -1.0, 1.0), None),
    ]
    out: list[Case] = []
    for label, arr, axis in arrays:
        params: AxisParam = {} if axis is None else {"axis": axis}
        exact = {"rtol": 0.0, "atol": 0.0}
        out.append(case(f"long/sum/{label}", "sum", [arr], np.sum(arr, axis=axis), **exact, **params))
        out.append(case(f"long/mean/{label}", "mean", [arr], np.mean(arr, axis=axis), **exact, **params))
        out.append(case(f"long/variance/{label}", "variance", [arr], np.var(arr, axis=axis), **exact, **params))
        out.append(case(f"long/std/{label}", "std", [arr], np.std(arr, axis=axis), **exact, **params))
        out.append(
            case(
                f"long/logsumexp/{label}", "logsumexp", [arr / 1000.0], sp.logsumexp(arr / 1000.0, axis=axis), **params
            )
        )
    vec = uniform(rng(407), (1000,))
    out.append(case("long/norm/2", "norm", [vec], np.linalg.norm(vec, ord=2), ord=2.0))
    return out
