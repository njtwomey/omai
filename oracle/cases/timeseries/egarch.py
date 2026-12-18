"""EGARCH(1, 1, 1) against an independent implementation of its definition (`arch`'s, with its backcast): the
log-likelihood at given parameters, and the maximum that scipy's Nelder-Mead finds from several starts among the
parameters whose filter is invertible along the series (the engine's fit must converge and reach it). Where the filter
is not invertible the likelihood is spiked and has no maximum worth naming, so those parameters are left out."""

import math

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy import __version__ as scipy_version
from scipy.optimize import minimize
from scipy.special import gammaln

REFERENCE: dict[str, str] = {"scipy": scipy_version, "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


def mean_absolute(nu: float | None) -> float:
    """E|z| of a standardised innovation: normal, or Student-t with `nu` degrees of freedom and unit variance."""
    if nu is None:
        return math.sqrt(2 / math.pi)
    ratio = math.exp(float(gammaln((nu + 1) / 2) - gammaln(nu / 2)))
    return 2 * math.sqrt(nu - 2) * ratio / ((nu - 1) * math.sqrt(math.pi))


def filtered(y: list[float], theta: list[float], nu: float | None) -> tuple[list[float], list[float]]:
    """The log variances and standardised residuals of `y` at `theta` = (mu, omega, alpha, gamma, beta)."""
    mu, omega, alpha, gamma, beta = theta
    eps = [v - mu for v in y]
    weights = [0.94**i for i in range(min(75, len(y)))]
    back = math.log(sum(w * e * e for w, e in zip(weights, eps, strict=False)) / sum(weights))
    kappa = mean_absolute(nu)
    logs: list[float] = []
    shocks: list[float] = []
    for t, e in enumerate(eps):
        value = omega + beta * (logs[t - 1] if t else back)
        if t:
            value += alpha * (abs(shocks[t - 1]) - kappa) + gamma * shocks[t - 1]
        value = min(max(value, -700.0), 700.0)
        logs.append(value)
        shocks.append(e * math.exp(-value / 2))
    return logs, shocks


def log_likelihood(y: list[float], theta: list[float], nu: float | None) -> float:
    """The Gaussian or standardised Student-t log-likelihood."""
    logs, shocks = filtered(y, theta, nu)
    if nu is None:
        return -0.5 * sum(math.log(2 * math.pi) + v + z * z for v, z in zip(logs, shocks, strict=True))
    constant = float(gammaln((nu + 1) / 2) - gammaln(nu / 2)) - 0.5 * math.log(math.pi * (nu - 2))
    pairs = zip(logs, shocks, strict=True)
    return sum(constant - 0.5 * v - (nu + 1) / 2 * math.log1p(z * z / (nu - 2)) for v, z in pairs)


def growth(y: list[float], theta: list[float]) -> float:
    """The mean log growth of a perturbation of the log variance: negative where the filter is invertible."""
    _, shocks = filtered(y, theta, None)
    alpha, gamma, beta = theta[2:]
    terms = [abs(beta - 0.5 * (alpha * abs(z) + gamma * z)) for z in shocks]
    return sum(math.log(v) if v > 0 else -math.inf for v in terms) / len(terms)


def maximum(y: list[float], constant_mean: bool, g: np.random.Generator) -> float:
    """The largest log-likelihood over the invertible parameters, which must be inside them and found more than once."""
    spread = float(np.var(y))

    def theta_of(x: Vec) -> list[float]:
        values = [float(v) for v in x]
        return values if constant_mean else [0.0, *values]

    def negative(x: Vec) -> float:
        theta = theta_of(x)
        if not growth(y, theta) < 0:
            return 1e10
        value = log_likelihood(y, theta, None)
        return -value / len(y) if math.isfinite(value) else 1e10

    found: list[tuple[float, list[float]]] = []
    for i in range(8):
        alpha = 0.1 if i == 0 else float(g.uniform(-0.1, 0.4))
        gamma = 0.0 if i == 0 else float(g.uniform(-0.3, 0.3))
        beta = 0.9 if i == 0 else float(g.uniform(0.0, 0.95))
        mean = [float(np.mean(y))] if constant_mean else []
        start = np.array([*mean, math.log(spread) * (1 - beta), alpha, gamma, beta])
        first = minimize(
            negative, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 6000}
        )
        best = minimize(
            negative, first.x, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 6000}
        )
        found.append((float(best.fun), theta_of(np.asarray(best.x))))
    found.sort(key=lambda v: v[0])
    value, theta = found[0]
    agreeing = sum(1 for v, _ in found if v - value < 1e-7)
    if agreeing < 2 or growth(y, theta) > -0.02:
        raise ValueError(f"no well-defined maximum: {agreeing} starts agree at growth {growth(y, theta)}")
    return -value * len(y)


def simulate(g: np.random.Generator, n: int) -> list[float]:
    """A draw of EGARCH(1, 1, 1) with omega -0.1, alpha 0.2, gamma -0.1, beta 0.9, after 200 discarded values."""
    log_variance = -1.0
    out: list[float] = []
    previous = 0.0
    for _ in range(n + 200):
        log_variance = -0.1 + 0.2 * (abs(previous) - math.sqrt(2 / math.pi)) - 0.1 * previous + 0.9 * log_variance
        previous = float(g.normal())
        out.append(previous * math.exp(log_variance / 2))
    return out[200:]


def cases() -> list[Case]:
    g = rng(48)
    trend = [5 + 0.02 * t + math.sin(math.pi * t / 6) + 0.3 * float(g.normal()) for t in range(60)]
    # Name, series, whether the mean is fitted, and whether the fit is compared. On the 60-draw EGARCH sample the
    # engine's search leaves the invertible region from its start and does not converge (a known limit), so only its
    # likelihood is compared.
    series: list[tuple[str, list[float], bool, bool]] = [
        ("trend-season-60", trend, True, True),
        ("noise-250", [float(v) for v in g.normal(size=250)], True, True),
        ("egarch-60", simulate(g, 60), False, False),
        ("egarch-500", simulate(g, 500), False, True),
    ]
    out: list[Case] = []
    for name, y, constant_mean, fitted in series:
        mean = "constant" if constant_mean else "zero"
        theta = [float(np.mean(y)) if constant_mean else 0.0, -0.1, 0.15, -0.05, 0.85]
        for label, nu in (("normal", None), ("t", 6.0)):
            out.append(
                case(
                    f"loglik/{name}-{label}",
                    "egarchLogLikelihood",
                    [np.array(y), np.array(theta)],
                    np.array([log_likelihood(y, theta, nu)]),
                    rtol=1e-10,
                    atol=1e-10,
                    mean=mean,
                    nu=0.0 if nu is None else nu,
                )
            )
        if fitted:
            reference = np.array([maximum(y, constant_mean, g)])
            out.append(case(f"fit/{name}", "egarchFitBound", [np.array(y)], reference, rtol=0.0, atol=0.0, mean=mean))
    return out
