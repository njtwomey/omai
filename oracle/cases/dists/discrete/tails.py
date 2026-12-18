"""Count laws of particular tails (dists/discrete/tails.ts) against scipy.stats."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy
from omai_oracle.distributions import Frozen, distribution_cases, method_case
from omai_oracle.fixture import Case
from scipy import integrate, special, stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}

type Array = npt.NDArray[np.float64]


def power_entropy(pmf: Callable[[Array], Array], low: int, terms: int = 200_000) -> float:
    """-sum p log p over the counts from `low`: `terms` of them, then the rest as an integral from half a step on.

    scipy sums the entropy of a power law only until its terms fall below a tolerance, which leaves out much of the
    tail.
    """
    head = special.entr(pmf(np.arange(low, low + terms, dtype=np.float64))).sum()
    edge = low + terms - 0.5
    # x = edge e^t turns the power tail into an exponential one.
    tail = integrate.quad(lambda t: float(special.entr(pmf(np.array(edge * np.exp(t))))) * edge * np.exp(t), 0, 60)[0]
    return float(head + tail)


def cases() -> list[Case]:
    q = np.array([0.001, 0.05, 0.3, 0.5, 0.77, 0.95, 0.999])
    counts = np.array([0.0, 1, 2, 3, 5, 8, 13, 40])
    out: list[Case] = []

    def add(
        label: str,
        family: str,
        params: list[float],
        dist: stats.rv_discrete,
        x: np.ndarray,
        skip: tuple[str, ...] = (),
        tolerances: dict[str, float] | None = None,
    ) -> None:
        # Arrays of shape [1], so that the moments have the shape the library gives them.
        arrays = [np.array([v]) for v in params]
        frozen: Frozen = dist(*arrays)
        out.extend(
            distribution_cases(
                label, family, arrays, frozen, x, q, discrete=True, skip=("isf", *skip), tolerances=tolerances
            )
        )

    for i, p in enumerate([0.3, 0.9]):
        add(
            f"logSeries/{i}",
            "logSeries",
            [p],
            stats.logser,
            counts,
            # scipy's logcdf is the log of a rounded cdf, which far out is one unit in the last place from 1.
            skip=("logCdf",),
            tolerances={"entropy": 1e-7, "logSf": 1e-8},
        )
    for i, lam in enumerate([0.1, 1.5]):
        add(f"planck/{i}", "planck", [lam], stats.planck, counts)
    for i, a in enumerate([0.2, 1.7]):
        # scipy takes the survival side as 1 - cdf, which loses figures far out.
        near = np.array([-8.0, -5, -2, -1, 0, 1, 3, 8])
        loose = {"sf": 1e-9, "logCdf": 1e-8, "logSf": 1e-8, "entropy": 1e-7}
        add(f"discreteLaplace/{i}", "discreteLaplace", [a], stats.dlaplace, near, tolerances=loose)
    for i, alpha in enumerate([1.5, 3.0]):
        add(f"yuleSimon/{i}", "yuleSimon", [alpha], stats.yulesimon, counts, skip=("entropy",))
        value = power_entropy(lambda k, a=alpha: a * special.beta(k, a + 1), 1)
        single = [np.array([alpha])]
        out.append(method_case(f"yuleSimon/{i}", "yuleSimon", "entropy", single, None, np.array([value]), rtol=1e-8))
    for i, a in enumerate([1.8, 4.5]):
        loose = {"sf": 1e-9, "logCdf": 1e-9, "logSf": 1e-9}
        add(f"zipf/{i}", "zipf", [a], stats.zipf, counts, skip=("entropy",), tolerances=loose)
        value = power_entropy(lambda k, a=a: k**-a / special.zeta(a), 1)
        out.append(method_case(f"zipf/{i}", "zipf", "entropy", [np.array([a])], None, np.array([value]), rtol=1e-8))
    for i, (a, n) in enumerate([(0.0, 5), (1.3, 40)]):
        params = [np.array([a]), np.array([float(n)])]
        frozen = stats.zipfian(*params)
        out += distribution_cases(f"zipfian/{i}", "zipfian", params, frozen, counts, q, discrete=True, skip=("isf",))
    for i, (mu1, mu2) in enumerate([(5.0, 2.0), (0.7, 6.0)]):
        add(
            f"skellam/{i}",
            "skellam",
            [mu1, mu2],
            stats.skellam,
            np.array([-6.0, -2, -1, 0, 1, 3, 5]),
            # scipy takes the CDF from Boost's noncentral chi-squared and the entropy from a truncated sum.
            tolerances={"cdf": 1e-9, "sf": 1e-9, "logCdf": 1e-9, "logSf": 1e-9, "entropy": 1e-7},
        )
        # Far out scipy's survival function is 1 - cdf; the pmf summed from there on is the reference.
        params = [np.array([mu1]), np.array([mu2])]
        far = np.array([15.0, 22])
        above = np.array([stats.skellam.pmf(np.arange(k + 1, k + 200), mu1, mu2).sum() for k in far])
        below = np.array([stats.skellam.pmf(np.arange(-k - 200, -k + 1), mu1, mu2).sum() for k in far])
        out.append(method_case(f"skellam/far{i}", "skellam", "sf", params, far, above))
        out.append(method_case(f"skellam/far{i}", "skellam", "cdf", params, -far, below))
    for i, (n, a, b) in enumerate([(3.0, 4.0, 2.0), (7.0, 2.5, 3.5)]):
        add(
            f"betaNegativeBinomial/{i}",
            "betaNegativeBinomial",
            [n, a, b],
            stats.betanbinom,
            counts,
            skip=("entropy",),
            tolerances={"logProb": 1e-9, "cdf": 1e-9, "sf": 1e-9, "logCdf": 1e-9, "logSf": 1e-8},
        )

        def pmf(k: Array, n: float = n, a: float = a, b: float = b) -> Array:
            choose = special.gammaln(n + k) - special.gammaln(k + 1) - special.gammaln(n)
            return np.exp(choose + special.betaln(a + n, b + k) - special.betaln(a, b))

        params = [np.array([v]) for v in (n, a, b)]
        label = f"betaNegativeBinomial/{i}"
        entropy = np.array([power_entropy(pmf, 0)])
        out.append(method_case(label, "betaNegativeBinomial", "entropy", params, None, entropy, rtol=1e-7))
    for i, probs in enumerate([[0.5, 0.5], [0.1, 0.9, 0.35, 0.6, 0.02]]):
        p = np.array(probs)
        out += distribution_cases(
            f"poissonBinomial/{i}",
            "poissonBinomial",
            [p],
            stats.poisson_binom(p),
            np.arange(-1.0, len(probs) + 2),
            q,
            discrete=True,
            skip=("isf",),
        )
    return out
