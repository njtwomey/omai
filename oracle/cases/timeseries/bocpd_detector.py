"""Bayesian online changepoint detection (timeseries/bocpd-detector.ts) against Adams and MacKay's recursion with scipy.

No installed library runs it, so the reference is the recursion written out here, with one change from the library's
form: each run's predictive is computed from the observations of that run, taken from the data (the conjugate posterior
of the segment), and not by updating sufficient statistics step by step. The predictive densities are scipy's: the
normal for a known variance, Student's t for the known-mean, normal-gamma cases, the negative binomial for Poisson
counts under a gamma prior and the Bernoulli for bits under a beta prior. A run of length r that has seen the data
continues with probability 1 - h and a new segment starts with probability h (a constant hazard h). Where a Student's t
predictive has at most two degrees of freedom its variance is infinite, and the library substitutes the squared scale;
the cases keep clear of those degrees of freedom, so no convention enters.

Each case gives, per step, the log predictive of the observation, the mean and standard deviation of the predictive
(the mixture over run lengths), the probability that a segment starts at this observation (run length 1 after it), the
most probable run length and its probability, and, at the end, the log evidence. The detector cases give the scores of
the change-point detector of anomaly/series-detectors.ts, which runs the same recursion on the series in its own
unit."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy import stats

REFERENCE: dict[str, str] = {"numpy": np.__version__}

type Vector = npt.NDArray[np.float64]
type Predictive = tuple[float, float, float]


def predictive(model: dict[str, float | str], run: Vector, y: float) -> Predictive:
    """The log density at y, and the mean and variance, of the posterior predictive of a run holding the data `run`."""
    n = len(run)
    kind = model["kind"]
    if kind == "mean":
        sigma, prior_mean, prior_std = float(model["sigma"]), float(model["priorMean"]), float(model["priorStd"])
        precision = 1.0 / prior_std**2 + n / sigma**2
        centre = (prior_mean / prior_std**2 + run.sum() / sigma**2) / precision
        variance = sigma**2 + 1.0 / precision
        return float(stats.norm.logpdf(y, centre, np.sqrt(variance))), float(centre), float(variance)
    if kind == "variance":
        known, alpha, beta = float(model["mean"]), float(model["alpha"]), float(model["beta"])
        alpha_n = alpha + n / 2.0
        beta_n = beta + 0.5 * float(np.sum((run - known) ** 2))
        dist = stats.t(df=2.0 * alpha_n, loc=known, scale=np.sqrt(beta_n / alpha_n))
        return float(dist.logpdf(y)), float(dist.mean()), float(dist.var())
    if kind == "mean-variance":
        mu0, kappa0 = float(model["mu0"]), float(model["kappa0"])
        alpha0, beta0 = float(model["alpha0"]), float(model["beta0"])
        kappa_n = kappa0 + n
        average = run.mean() if n else 0.0
        mu_n = (kappa0 * mu0 + run.sum()) / kappa_n
        alpha_n = alpha0 + n / 2.0
        spread = float(np.sum((run - average) ** 2)) if n else 0.0
        beta_n = beta0 + 0.5 * spread + 0.5 * kappa0 * n * (average - mu0) ** 2 / kappa_n
        scale = np.sqrt(beta_n * (kappa_n + 1.0) / (alpha_n * kappa_n))
        dist = stats.t(df=2.0 * alpha_n, loc=mu_n, scale=scale)
        return float(dist.logpdf(y)), float(dist.mean()), float(dist.var())
    if kind == "rate":
        shape_n = float(model["shape"]) + run.sum()
        rate_n = float(model["rate"]) + n
        nb = stats.nbinom(shape_n, rate_n / (rate_n + 1.0))
        return float(nb.logpmf(y)), float(nb.mean()), float(nb.var())
    if kind == "bernoulli":
        p = (float(model["alpha"]) + run.sum()) / (float(model["alpha"]) + float(model["beta"]) + n)
        return float(stats.bernoulli.logpmf(y, p)), float(p), float(p * (1.0 - p))
    raise ValueError(kind)


def bocpd(y: Vector, model: dict[str, float | str], hazard: float) -> dict[str, npt.NDArray[np.float64]]:
    """The run-length posterior by Adams and MacKay: weights of the runs that began at each earlier step."""
    steps = len(y)
    weights = {0: 1.0}
    out: dict[str, list[float]] = {
        k: []
        for k in (
            "logPredictive",
            "predictiveMean",
            "predictiveStd",
            "changeProbability",
            "mapRunLength",
            "mapProbability",
        )
    }
    for t in range(steps):
        starts = list(weights)
        stats_of = [predictive(model, y[s:t], float(y[t])) for s in starts]
        w = np.array([weights[s] for s in starts])
        logp = np.array([p[0] for p in stats_of])
        means = np.array([p[1] for p in stats_of])
        variances = np.array([p[2] for p in stats_of])
        mean = float(np.sum(w * means))
        second = float(np.sum(w * (variances + means**2)))
        joint = w * np.exp(logp)
        evidence = float(joint.sum())
        posterior = joint / evidence
        lengths = np.array([t - s + 1 for s in starts])
        best = int(np.argmax(posterior))
        out["logPredictive"].append(float(np.log(evidence)))
        out["predictiveMean"].append(mean)
        out["predictiveStd"].append(float(np.sqrt(max(0.0, second - mean**2))))
        out["changeProbability"].append(float(posterior[lengths == 1].sum()))
        out["mapRunLength"].append(float(lengths[best]))
        out["mapProbability"].append(float(posterior[best]))
        weights = {s: float(p) * (1.0 - hazard) for s, p in zip(starts, posterior, strict=True)}
        weights[t + 1] = hazard
        total = sum(weights.values())
        weights = {s: v / total for s, v in weights.items()}
    result = {k: np.array(v) for k, v in out.items()}
    result["logEvidence"] = np.asarray(float(np.sum(result["logPredictive"])))
    return result


def change_point_scores(y: Vector, shift: str, hazard: float, delay: int) -> tuple[Vector, float, float]:
    """The scores of anomaly/series-detectors.ts' change-point detector: the series centred on its median and divided by
    the noise of its successive differences (1.4826 times their median absolute deviation over the square root of two),
    the segment's prior as wide as the series is in that unit (at least 3), and the score of a value the posterior
    probability that a segment starts there, read `delay` values later (or after the last value, for the last ones). The
    first value starts the first segment and scores 0."""
    centre = float(np.median(y))
    steps = np.diff(y)
    deviation = float(np.median(np.abs(steps - np.median(steps))))
    robust = 1.4826 * deviation / np.sqrt(2.0)
    std = float(np.std(y))
    noise = robust if robust > 0 else (std or 1.0)
    spread = max(3.0, std / noise)
    z = (y - centre) / noise
    model: dict[str, float | str] = (
        {"kind": "mean", "sigma": 1.0, "priorMean": 0.0, "priorStd": spread}
        if shift == "mean"
        else {"kind": "mean-variance", "mu0": 0.0, "kappa0": 1.0 / spread**2, "alpha0": 1.0, "beta0": 1.0}
    )
    n = len(z)
    weights = {0: 1.0}
    scores = np.zeros(n)
    for t in range(n):
        starts = list(weights)
        joint = np.array([weights[s] * np.exp(predictive(model, z[s:t], float(z[t]))[0]) for s in starts])
        posterior = joint / joint.sum()
        for s, p in zip(starts, posterior, strict=True):
            # A start is read once its run holds `delay` values, or at the end.
            if s > 0 and (t - s + 1 == delay or (t == n - 1 and t - s + 1 < delay)):
                scores[s] = float(p)
        weights = {s: float(p) * (1.0 - hazard) for s, p in zip(starts, posterior, strict=True)}
        weights[t + 1] = hazard
    return scores, centre, noise


def cases() -> list[Case]:
    g = rng(5)
    mean_series = np.concatenate([g.normal(0.0, 0.5, 25), g.normal(3.0, 0.5, 20), g.normal(-1.0, 0.5, 20)])
    variance_series = np.concatenate([g.normal(0.0, 0.5, 30), g.normal(0.0, 2.0, 30), g.normal(0.0, 0.5, 20)])
    both_series = np.concatenate([g.normal(0.0, 0.5, 30), g.normal(2.0, 1.5, 30), g.normal(-1.0, 0.4, 20)])
    count_series = np.concatenate([g.poisson(2.0, 30), g.poisson(9.0, 30), g.poisson(3.0, 20)]).astype(np.float64)
    bit_series = np.concatenate([g.binomial(1, 0.15, 40), g.binomial(1, 0.85, 40)]).astype(np.float64)
    models: list[tuple[str, Vector, dict[str, float | str], float]] = [
        ("mean", mean_series, {"kind": "mean", "sigma": 0.5, "priorMean": 0.0, "priorStd": 5.0}, 0.05),
        ("mean/hazard-0.2", mean_series, {"kind": "mean", "sigma": 0.6, "priorMean": 1.0, "priorStd": 2.0}, 0.2),
        ("variance", variance_series, {"kind": "variance", "mean": 0.0, "alpha": 3.0, "beta": 2.0}, 0.05),
        (
            "mean-variance",
            both_series,
            {"kind": "mean-variance", "mu0": 0.0, "kappa0": 0.1, "alpha0": 2.0, "beta0": 1.0},
            0.04,
        ),
        ("rate", count_series, {"kind": "rate", "shape": 2.0, "rate": 0.4}, 0.05),
        ("bernoulli", bit_series, {"kind": "bernoulli", "alpha": 1.0, "beta": 1.0}, 0.05),
    ]
    out: list[Case] = []
    for name, y, model, hazard in models:
        knobs = {k: v for k, v in model.items() if k != "kind"}
        out.append(
            case(
                f"bocpd/{name}",
                "bocpd",
                [y],
                bocpd(y, model, hazard),
                rtol=1e-9,
                atol=1e-10,
                model=str(model["kind"]),
                hazardRate=hazard,
                **knobs,
            )
        )
    for shift, y, hazard, delay in [("mean", mean_series, 0.01, 10), ("mean-and-variance", both_series, 0.02, 5)]:
        scores, centre, noise = change_point_scores(y, shift, hazard, delay)
        out.append(
            case(
                f"detector/{shift}",
                "detector",
                [y],
                {"scores": scores, "centre": np.asarray(centre), "noise": np.asarray(noise)},
                rtol=1e-9,
                atol=1e-10,
                shift=shift,
                hazard=hazard,
                delay=delay,
            )
        )
    return out
