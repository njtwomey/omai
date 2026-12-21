"""The adaptive and the relaxed lasso against scikit-learn's Lasso. The adaptive lasso is the lasso on the columns
divided by their penalty factors 1 / |b_j|^nu (b the least-squares fit), its coefficients divided by the factors again;
the relaxed lasso is the lasso at alpha for the support, then the lasso at phi alpha (least squares at phi = 0) on that
support."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.linear_model import Lasso, LinearRegression

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def lasso(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """scikit-learn's lasso run to a tight duality gap."""
    fit = Lasso(alpha=alpha, tol=1e-14, max_iter=1_000_000).fit(x, y)
    return np.asarray(fit.coef_, dtype=np.float64), float(fit.intercept_)


def cases() -> list[Case]:
    g = rng(2006)
    n, d = 60, 5
    x = g.normal(size=(n, d))
    y = x @ np.array([3.0, -2.0, 0.0, 0.0, 1.0]) + 0.5 + 0.8 * g.normal(size=n)
    out: list[Case] = []
    ols = np.asarray(LinearRegression().fit(x, y).coef_, dtype=np.float64)
    for nu in [1.0, 2.0]:
        for alpha in [0.05, 0.3]:
            factors = 1.0 / np.abs(ols) ** nu
            coef, intercept = lasso(x / factors, y, alpha)
            out.append(
                case(
                    f"adaptive/nu{nu:g}/alpha{alpha:g}",
                    "adaptive",
                    [x, y],
                    {"coef": coef / factors, "intercept": np.asarray(intercept), "weights": factors},
                    rtol=1e-6,
                    atol=1e-8,
                    nu=nu,
                    alpha=alpha,
                )
            )
    alpha = 0.4
    first, _ = lasso(x, y, alpha)
    support = np.flatnonzero(first)
    for phi in [0.0, 0.5, 1.0]:
        if phi == 0.0:
            refit = LinearRegression().fit(x[:, support], y)
            part, intercept = np.asarray(refit.coef_, dtype=np.float64), float(refit.intercept_)
        else:
            part, intercept = lasso(x[:, support], y, phi * alpha)
        coef = np.zeros(d)
        coef[support] = part
        out.append(
            case(
                f"relaxed/phi{phi:g}",
                "relaxed",
                [x, y],
                {"coef": coef, "intercept": np.asarray(intercept), "support": support.astype(np.float64)},
                rtol=1e-6,
                atol=1e-8,
                alpha=alpha,
                phi=phi,
            )
        )
    return out
