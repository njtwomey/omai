"""The GARCH filter (timeseries/volatility.ts) against the recursion of the `arch` package, written out in numpy.

`arch` is not installed, so the reference is its recursion transcribed from its documentation and source: with
residuals e_t = y_t - mu (mu = 0 for a zero mean),

    sigma2_t = omega + sum_i alpha_i e2_(t-i) + sum_k gamma_k e2_(t-k) [e_(t-k) < 0] + sum_j beta_j sigma2_(t-j),

where every pre-sample squared residual and variance is the backcast (the 0.94-weighted mean of the first 75 squared
residuals) and every pre-sample asymmetric term is half of it. The log-likelihood is the Gaussian one, or the Student-t
one of standardised innovations (unit variance, so scipy's t has scale sqrt(sigma2 (nu - 2) / nu)). The reference is
written with arrays padded by the pre-sample values, and not with the library's lag buffers. Each case gives, per step,
the conditional variance, the standardised residual and the log-likelihood so far."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy import stats

REFERENCE: dict[str, str] = {"numpy": np.__version__}

type Vector = npt.NDArray[np.float64]


def backcast(resid: Vector) -> float:
    """arch's pre-sample value: the mean of the first min(75, n) squared residuals with weights 0.94 ** i."""
    tau = min(75, len(resid))
    weights = 0.94 ** np.arange(tau)
    return float(np.sum(weights / weights.sum() * resid[:tau] ** 2))


def garch_filter(
    y: Vector, mu: float, omega: float, alpha: list[float], gamma: list[float], beta: list[float], nu: float | None
) -> npt.NDArray[np.float64]:
    """The variance, standardised residual and cumulative log-likelihood at each step, one row per step."""
    resid = y - mu
    n = len(y)
    p, o, q = len(alpha), len(gamma), len(beta)
    back = backcast(resid)
    lags = max(p, o, q)
    # Index lags + t holds step t; the first `lags` entries are the pre-sample values.
    sq = np.concatenate([np.full(lags, back), resid**2])
    asym = np.concatenate([np.full(lags, 0.5 * back), np.where(resid < 0, resid**2, 0.0)])
    sigma2 = np.concatenate([np.full(lags, back), np.zeros(n)])
    out = np.zeros((n, 3))
    total = 0.0
    for t in range(n):
        i = lags + t
        value = omega
        value += sum(alpha[k] * sq[i - 1 - k] for k in range(p))
        value += sum(gamma[k] * asym[i - 1 - k] for k in range(o))
        value += sum(beta[k] * sigma2[i - 1 - k] for k in range(q))
        sigma2[i] = value
        if nu is None:
            total += float(stats.norm.logpdf(resid[t], 0.0, np.sqrt(value)))
        else:
            total += float(stats.t.logpdf(resid[t], nu, 0.0, np.sqrt(value * (nu - 2.0) / nu)))
        out[t] = value, resid[t] / np.sqrt(value), total
    return out


def returns(g: np.random.Generator, n: int) -> Vector:
    """A GARCH(1,1)-like series with a mean of 0.1: volatility clusters, so the filter has something to follow."""
    e = np.zeros(n)
    s2 = 0.5
    for t in range(n):
        e[t] = np.sqrt(s2) * g.standard_t(8) * np.sqrt(6.0 / 8.0)
        s2 = 0.1 + 0.12 * e[t] ** 2 + 0.8 * s2
    return 0.1 + e


def cases() -> list[Case]:
    g = rng(1998)
    y = returns(g, 160)
    out: list[Case] = []
    specs: list[tuple[str, int, int, int, str, float | None]] = [
        ("garch11/normal", 1, 0, 1, "constant", None),
        ("garch11/t", 1, 0, 1, "constant", 7.0),
        ("garch11/zero-mean", 1, 0, 1, "zero", None),
        ("garch21/normal", 2, 0, 1, "constant", None),
        ("garch12/t", 1, 0, 2, "constant", 5.5),
        ("gjr11/normal", 1, 1, 1, "constant", None),
        ("gjr21/t", 2, 1, 1, "zero", 9.0),
        ("gjr22/normal", 2, 2, 2, "constant", None),
        ("arch2/normal", 2, 0, 0, "constant", None),
        ("arch1/t", 1, 0, 0, "zero", 6.0),
    ]
    for name, p, o, q, mean, nu in specs:
        mu = 0.1 if mean == "constant" else 0.0
        alpha = [0.08, 0.05, 0.03][:p]
        gamma = [0.1, 0.04][:o]
        beta = [0.7, 0.1][:q]
        omega = 0.06 if q else 0.4
        run = garch_filter(y, mu, omega, alpha, gamma, beta, nu)
        params: dict[str, float | str | list[float]] = {
            "p": p,
            "o": o,
            "q": q,
            "mean": mean,
            "mu": mu,
            "omega": omega,
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
        }
        if nu is not None:
            params["nu"] = nu
            params["distribution"] = "t"
        out.append(case(f"garch-filter/{name}", "garchFilter", [y], run, rtol=1e-10, atol=1e-10, **params))
    return out
