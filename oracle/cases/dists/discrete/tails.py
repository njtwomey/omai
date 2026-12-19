"""Count laws of particular tails (dists/discrete/tails.ts) against scipy.stats, and against mpmath far out and near
the bounds of their parameters, where scipy's own sums and log-gamma differences lose their figures."""

from collections.abc import Callable
from typing import SupportsFloat, cast

import mpmath as mp
import numpy as np
import numpy.typing as npt
import scipy
from omai_oracle.distributions import Frozen, distribution_cases, method_case
from omai_oracle.fixture import Case
from scipy import integrate, special, stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "mpmath": mp.__version__}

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
    return out + edge_cases()


def to_float(value: object) -> float:
    """An mpmath number as a float."""
    return float(cast(SupportsFloat, value))


def series_entropy(logp: Callable[[SupportsFloat], SupportsFloat], low: int, terms: int = 20_000) -> float:
    """-sum p log p from `low`: `terms` terms, then the rest as an integral in t with k = edge e^t, out to e^3200."""
    head = mp.fsum(-mp.exp(logp(mp.mpf(k))) * logp(mp.mpf(k)) for k in range(low, low + terms))
    edge = mp.mpf(low + terms) - mp.mpf("0.5")

    def integrand(t: SupportsFloat) -> SupportsFloat:
        k = edge * mp.exp(t)
        lp = logp(k)
        return -mp.exp(lp) * lp * k

    tail = mp.quad(integrand, [0, 5, 20, 50, 100, 200, 400, 800, 1600, 3200])
    return to_float(head) + to_float(tail)


def edge_cases() -> list[Case]:
    """mpmath at 40 to 60 digits: the log pmf of a power tail at huge counts, and entropies with half their mass far
    out."""
    mp.mp.dps = 40
    out: list[Case] = []
    # betaNegativeBinomial(0.5, 0.5, 2): its log pmf at counts where log-gamma differences cancel (60 digits).
    n, a, b = mp.mpf("0.5"), mp.mpf("0.5"), mp.mpf(2)

    def bnb(at: SupportsFloat) -> SupportsFloat:
        k = mp.mpf(at)
        with mp.workdps(60):
            return (
                mp.loggamma(n + k)
                - mp.loggamma(k + 1)
                - mp.loggamma(n)
                + mp.loggamma(a + n)
                + mp.loggamma(b + k)
                - mp.loggamma(a + n + b + k)
                - mp.log(mp.beta(a, b))
            )

    ks = np.array([1e3, 1e10, 1e20, 1e30])
    params = [np.array([0.5]), np.array([0.5]), np.array([2.0])]
    far = np.array([to_float(bnb(mp.mpf(k))) for k in ks])
    out.append(method_case("edge/betaNegativeBinomial", "betaNegativeBinomial", "logProb", params, ks, far, rtol=1e-12))
    # yuleSimon(0.1): a tail k^-1.1 that holds most of the entropy; the log pmf by its expansion past 1e25.
    alpha = mp.mpf("0.1")

    def yule(at: SupportsFloat) -> SupportsFloat:
        k = mp.mpf(at)
        if k < mp.mpf("1e25"):
            return mp.log(alpha) + mp.loggamma(k) + mp.loggamma(alpha + 1) - mp.loggamma(k + alpha + 1)
        return mp.log(alpha) + mp.loggamma(alpha + 1) - (alpha + 1) * mp.log(k) - alpha * (alpha + 1) / (2 * k)

    value = np.array([series_entropy(yule, 1)])
    out.append(method_case("edge/yuleSimon", "yuleSimon", "entropy", [np.array([0.1])], None, value, rtol=1e-8))
    # zipf(1.05): the same near its bound a = 1.
    s = mp.mpf("1.05")
    log_zeta = mp.log(mp.zeta(s))

    def zeta_law(k: SupportsFloat) -> SupportsFloat:
        return -s * mp.log(k) - log_zeta

    value = np.array([series_entropy(zeta_law, 1)])
    out.append(method_case("edge/zipf", "zipf", "entropy", [np.array([1.05])], None, value, rtol=1e-8))
    # logSeries(0.999): a geometric tail of 0.999^k, near the bound p = 1.
    p = mp.mpf("0.999")
    log_norm = mp.log(-mp.log1p(-p))

    def log_series(k: SupportsFloat) -> SupportsFloat:
        return k * mp.log(p) - mp.log(k) - log_norm

    value = np.array([series_entropy(log_series, 1)])
    out.append(method_case("edge/logSeries", "logSeries", "entropy", [np.array([0.999])], None, value, rtol=1e-8))
    return out
