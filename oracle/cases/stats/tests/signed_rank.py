"""The Bayesian signed-rank test against the sampling of Benavoli et al. (2014) written out in numpy: Dirichlet weights
over the differences and the prior's pseudo-observation at 0, and in each draw the weight of the pairs whose mean falls
in each region. The draws differ, so the shares agree only to Monte Carlo error."""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def _shares(differences: FloatArray, rope: float, prior: float, seed: int, draws: int) -> FloatArray:
    z = np.concatenate([[0.0], differences])
    weights = rng(seed).dirichlet(np.concatenate([[prior], np.ones(len(differences))]), size=draws)
    sums = z[:, None] + z[None, :]
    left = np.einsum("si,ij,sj->s", weights, (sums < -2 * rope).astype(np.float64), weights)
    right = np.einsum("si,ij,sj->s", weights, (sums > 2 * rope).astype(np.float64), weights)
    theta = np.stack([left, 1 - left - right, right], axis=1)
    winners = np.argmax(theta, axis=1)
    return np.asarray([np.mean(winners == k) for k in range(3)], dtype=np.float64)


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, mean, spread, rope, prior in [
        ("small-edge", 1, 0.02, 0.05, 0.01, 1.0),
        ("wide-rope", 2, 0.0, 0.03, 0.05, 1.0),
        ("behind", 3, -0.03, 0.04, 0.0, 0.5),
    ]:
        differences = np.round(rng(seed).normal(mean, spread, size=12), 4)
        output = {"shares": _shares(differences, rope, prior, 100 + seed, 100000)}
        out.append(case(name, "signed", [differences], output, rtol=0.0, atol=0.015, rope=rope, prior=prior))
    return out
