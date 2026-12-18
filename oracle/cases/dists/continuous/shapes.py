"""Laws of particular shapes (dists/continuous/shapes.ts) against scipy.stats and torch.distributions."""

import numpy as np
import scipy
import torch
from omai_oracle.distributions import METHODS, distribution_cases, method_case
from omai_oracle.fixture import Case
from scipy import stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "torch": torch.__version__}

# Family, scipy distribution, shape settings, methods scipy gets less exactly than the usual tolerance.
FAMILIES: tuple[tuple[str, stats.rv_continuous, tuple[tuple[float, ...], ...], dict[str, float]], ...] = (
    ("arcsine", stats.arcsine, ((),), {"entropy": 1e-7}),
    ("semicircular", stats.semicircular, ((),), {}),
    ("doubleWeibull", stats.dweibull, ((0.7,), (2.5,)), {"entropy": 1e-7}),
    ("generalisedNormal", stats.gennorm, ((0.8,), (1.0,), (4.0,)), {}),
    ("generalisedLogistic", stats.genlogistic, ((0.4,), (3.0,)), {"entropy": 1e-8}),
    ("exponentiallyModifiedNormal", stats.exponnorm, ((0.5,), (2.5,)), {"entropy": 1e-7, "ppf": 1e-9, "isf": 1e-8}),
    ("levy", stats.levy, ((),), {"entropy": 1e-7}),
    ("leftLevy", stats.levy_l, ((),), {"entropy": 1e-7}),
    (
        "normalInverseGaussian",
        stats.norminvgauss,
        ((2.0, 0.5), (1.2, -0.9)),
        # scipy integrates the density for the CDF and inverts that numerically for the quantiles.
        {"cdf": 1e-8, "sf": 1e-8, "logCdf": 1e-8, "logSf": 1e-8, "ppf": 1e-7, "isf": 1e-7, "entropy": 1e-7},
    ),
    (
        "tukeyLambda",
        stats.tukeylambda,
        ((-0.3,), (0.0,), (0.5,), (2.5,)),
        # Cephes finds the probability by bisection to about 1e-11.
        {"logProb": 1e-8, "cdf": 1e-8, "sf": 1e-8, "logCdf": 1e-8, "logSf": 1e-8, "entropy": 1e-7, "variance": 1e-9},
    ),
    ("wrappedCauchy", stats.wrapcauchy, ((0.3,), (0.85,)), {"entropy": 1e-7, "mean": 1e-7, "variance": 1e-7}),
)

# What scipy does not have, or has only roughly: moments of the wrapped Cauchy come from quadrature.
SKIPPED: dict[str, tuple[str, ...]] = {"wrappedCauchy": ("isf",)}


def cases() -> list[Case]:
    levels = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    q = np.array([0.001, 0.05, 0.3, 0.77, 0.95, 0.999])
    out: list[Case] = []
    for family, dist, settings, tolerances in FAMILIES:
        for i, shapes in enumerate(settings):
            for j, (loc, scale) in enumerate([(0.0, 1.0), (1.5, 2.5)]):
                # Arrays of shape [1], so that the moments have the shape the library gives them.
                params = [np.array([v]) for v in (*shapes, loc, scale)]
                frozen = dist(*params)
                x = np.asarray(frozen.ppf(levels), dtype=np.float64)
                out += distribution_cases(
                    f"{family}/{i}{j}",
                    family,
                    params,
                    frozen,
                    x,
                    q,
                    skip=SKIPPED.get(family, ()),
                    tolerances=tolerances,
                )
    return out + continuous_bernoulli(q)


def continuous_bernoulli(q: np.ndarray) -> list[Case]:
    out: list[Case] = []
    x = np.array([0.0, 0.1, 0.35, 0.5, 0.8, 1.0])
    for i, p in enumerate([0.02, 0.3, 0.5, 0.85]):
        probs = np.array([p])
        frozen = torch.distributions.ContinuousBernoulli(torch.tensor(probs, dtype=torch.float64))
        at = torch.tensor(x, dtype=torch.float64)
        levels = torch.tensor(q, dtype=torch.float64)
        values: dict[str, tuple[np.ndarray | None, torch.Tensor]] = {
            "logProb": (x, frozen.log_prob(at)),
            "cdf": (x, frozen.cdf(at)),
            "ppf": (q, frozen.icdf(levels)),
            "mean": (None, frozen.mean),
            "variance": (None, frozen.variance),
            "entropy": (None, frozen.entropy()),
        }
        for m in METHODS:
            if m not in values:
                continue
            arg, value = values[m]
            label = f"continuousBernoulli/{i}"
            out.append(method_case(label, "continuousBernoulli", m, [probs], arg, value.numpy(), atol=1e-12))
    return out
