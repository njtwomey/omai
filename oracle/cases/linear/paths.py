"""Elastic-net and lasso paths against scikit-learn's enet_path: coordinate descent along a decreasing penalty grid,
warm-started, on centred data (enet_path fits no intercept), for a tall design (the engine's Gram form) and a wide one
(its residual form); the engine runs both forms on both."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.linear_model import enet_path

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(2004)
    out: list[Case] = []
    for name, n, d in [("tall", 60, 8), ("wide", 20, 30)]:
        x = g.normal(size=(n, d))
        x[:, 1] += 0.7 * x[:, 0]
        b = np.zeros(d)
        b[:3] = [2.0, -1.5, 1.0]
        y = x @ b + 0.3 * g.normal(size=n)
        x = x - x.mean(axis=0)
        y = y - y.mean()
        for ratio in (1.0, 0.5):
            alphas, coefs, _ = enet_path(x, y, l1_ratio=ratio, alphas=12, eps=1e-2, tol=1e-12, max_iter=100_000)  # pyright: ignore[reportArgumentType] sklearn 1.9 accepts an int; its stub types the sentinel `str`
            out.append(
                case(
                    f"enetPath/{name}/{ratio}",
                    "enetPath",
                    [x, y],
                    np.asarray(coefs).T,
                    rtol=1e-6,
                    atol=1e-8,
                    l1Ratio=ratio,
                    alphas=[float(a) for a in alphas],
                )
            )
    return out
