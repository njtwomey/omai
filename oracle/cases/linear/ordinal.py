"""Ordinal regression against statsmodels' OrderedModel (cumulative links logit, probit, cloglog and loglog): slopes,
thresholds, log-likelihood, slope standard errors and the category probabilities. The adjacent-category model (no
statsmodels class) is its likelihood written with scipy's softmax and distributions, minimised by scipy's BFGS."""

import numpy as np
import scipy.special as sp
import scipy.stats as st
import statsmodels
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.optimize import minimize
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.numdiff import approx_hess

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def _adjacent_proba(params: NDArray[np.float64], x: NDArray[np.float64], k: int, link: str) -> NDArray[np.float64]:
    d = x.shape[1]
    z = (x @ params[:d])[:, None] - params[d:][None, :]
    dist = st.logistic if link == "logit" else st.norm
    odds = dist.logcdf(z) - dist.logsf(z)
    scores = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(odds, axis=1)], axis=1)
    return np.asarray(sp.softmax(scores, axis=1), dtype=np.float64)


def _adjacent(name: str, x: NDArray[np.float64], y: NDArray[np.float64], k: int, link: str) -> Case:
    d = x.shape[1]
    index = y.astype(np.int64)

    def nll(params: NDArray[np.float64]) -> float:
        p = _adjacent_proba(params, x, k, link)
        return float(-np.sum(np.log(p[np.arange(x.shape[0]), index])))

    res = minimize(nll, np.zeros(d + k - 1), method="BFGS", options={"gtol": 1e-8, "maxiter": 5000})
    theta = np.asarray(res.x, dtype=np.float64)
    covariance = np.linalg.inv(np.asarray(approx_hess(theta, nll), dtype=np.float64))
    return case(
        f"adjacent/{name}/{link}",
        "adjacent",
        [x, y],
        {
            "coef": theta[:d],
            "thresholds": theta[d:],
            "logLikelihood": np.array(-float(res.fun)),
            "bse": np.sqrt(np.diag(covariance))[:d],
            "proba": _adjacent_proba(theta, x[:10], k, link),
        },
        rtol=1e-4,
        atol=1e-5,
        link=link,
    )


def cases() -> list[Case]:
    g = rng(1951)
    out: list[Case] = []
    links = {"logit": "logit", "probit": "probit", "cloglog": st.gumbel_l, "loglog": st.gumbel_r}
    for name, n, d, k in [("three", 120, 2, 3), ("five", 200, 3, 5)]:
        x = g.normal(size=(n, d))
        latent = x @ np.linspace(1.0, -0.7, d) + g.logistic(size=n)
        cuts = np.quantile(latent, np.linspace(0, 1, k + 1)[1:-1])
        y = np.searchsorted(cuts, latent).astype(np.float64)
        for link, distr in links.items():
            res = OrderedModel(y, x, distr=distr).fit(  # pyright: ignore[reportArgumentType]
                method="bfgs", disp=False, gtol=1e-10, maxiter=5000
            )
            thresholds = np.asarray(res.model.transform_threshold_params(res.params))[1:-1]
            out.append(
                case(
                    f"cumulative/{name}/{link}",
                    "cumulative",
                    [x, y],
                    {
                        "coef": np.asarray(res.params)[:d],
                        "thresholds": thresholds,
                        "logLikelihood": np.array(float(res.llf)),
                        "bse": np.asarray(res.bse)[:d],
                        "proba": np.asarray(res.model.predict(res.params, exog=x[:10])),
                    },
                    rtol=1e-5,
                    atol=1e-6,
                    link=link,
                )
            )
        for link in ["logit", "probit"]:
            out.append(_adjacent(name, x, y, k, link))
    return out
