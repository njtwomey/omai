"""Checks of a fitted model (probprog/validation): the leave-one-out probability integral transform, R squared, prior
and likelihood sensitivity by power-scaling and leave-future-out cross-validation, against ArviZ (arviz-stats
`loo_pit`, `psense`, `lfo_cv` and the R squared of its array functions)."""

import importlib.metadata
from typing import Any

import arviz_base as azb
import arviz_stats as azs
import numpy as np
import numpy.typing as npt
import xarray as xr
from arviz_stats.base.array import array_stats
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.stats import norm, poisson

REFERENCE: dict[str, str] = {
    "arviz-stats": importlib.metadata.version("arviz-stats"),
    "arviz-base": importlib.metadata.version("arviz-base"),
    "numpy": np.__version__,
    "scipy": importlib.metadata.version("scipy"),
}

azs_any: Any = azs
azb_any: Any = azb
array_any: Any = array_stats


def pit_values(ll: FloatArray, replicated: FloatArray, observed: FloatArray) -> FloatArray:
    """ArviZ's LOO-PIT of one chain of draws (ties broken by numpy's default_rng(214))."""
    tree: Any = azb_any.from_dict(
        {
            "posterior": {"mu": np.zeros((1, ll.shape[0]))},
            "log_likelihood": {"y": ll[None, :, :]},
            "posterior_predictive": {"y": replicated[None, :, :]},
            "observed_data": {"y": observed},
        }
    )
    return np.asarray(azs_any.loo_pit(tree)["y"].values, dtype=np.float64)


def pit_cases() -> list[Case]:
    g = rng(41)
    out: list[Case] = []
    s, n = 200, 12
    y = g.normal(0.5, 1.0, size=n)
    mu = g.normal(y.mean(), 1.0 / np.sqrt(n), size=s)
    for name, sigma in [("good", 1.0), ("narrow", 0.5), ("wide", 2.5)]:
        ll = np.asarray(norm.logpdf(y[None, :], mu[:, None], sigma))
        reps = g.normal(mu[:, None], sigma, size=(s, n))
        out.append(case(f"looPit/{name}", "looPit", [ll, reps, y], pit_values(ll, reps, y), rtol=1e-10, atol=1e-12))
    counts = g.poisson(3.0, size=n).astype(np.float64)
    rate = g.gamma(1.0 + counts.sum(), 1.0 / (1.0 + n), size=s)
    ll = np.asarray(poisson.logpmf(counts[None, :], rate[:, None]))
    reps = g.poisson(rate[:, None], size=(s, n)).astype(np.float64)
    # The uniforms ArviZ breaks ties with, one per observation.
    ties = np.random.default_rng(214).uniform(size=n)
    out.append(case("looPit/counts", "looPitTies", [ll, reps, counts, ties], pit_values(ll, reps, counts), rtol=1e-10))
    return out


def r2_cases() -> list[Case]:
    g = rng(42)
    s, n = 50, 30
    x = g.normal(size=n)
    y = 0.8 * x + g.normal(0.0, 0.6, size=n)
    mu = g.normal(0.8, 0.1, size=(s, 1)) * x[None, :] + g.normal(0.0, 0.1, size=(s, 1))
    sigma = np.abs(g.normal(0.6, 0.05, size=s))
    probabilities = 1.0 / (1.0 + np.exp(-2.0 * mu))
    by_sd = np.asarray(array_any.bayesian_r2(mu, sigma, "sd", False))
    by_var = np.asarray(array_any.bayesian_r2(mu, sigma**2, "var", False))
    binary = np.asarray(array_any.bayesian_r2(probabilities, None, "sd", False))
    residual = np.asarray(array_any.residual_r2(y, mu, False))
    return [
        case("r2/sigma", "r2Sigma", [mu, sigma], by_sd),
        case("r2/variance", "r2Variance", [mu, sigma**2], by_var),
        case("r2/bernoulli", "r2Bernoulli", [probabilities], binary),
        case("r2/residual", "r2Residual", [y, mu], residual),
    ]


def psense_cases() -> list[Case]:
    """Normal means with a normal prior, the posterior sampled exactly: a conflict, a strong prior and neither."""
    g = rng(43)
    out: list[Case] = []
    s = 400
    settings = [("conflict", 0.0, 0.5, 2.0, 5), ("strongPrior", 0.0, 0.1, 0.1, 3), ("weak", 0.0, 20.0, 1.0, 12)]
    for name, prior_mean, prior_sd, truth, n in settings:
        y = g.normal(truth, 1.0, size=(n, 2))
        precision = 1.0 / prior_sd**2 + n
        post_mean = (prior_mean / prior_sd**2 + y.sum(axis=0)) / precision
        theta = g.normal(post_mean, 1.0 / np.sqrt(precision), size=(s, 2))
        log_prior = np.asarray(norm.logpdf(theta, prior_mean, prior_sd))
        ll = np.asarray(norm.logpdf(y[None, :, :], theta[:, None, :], 1.0)).reshape(s, -1)
        tree: Any = azb_any.from_dict(
            {
                "posterior": {"theta": theta[None, :, :]},
                "log_likelihood": {"y": ll[None, :, :]},
                "log_prior": {"theta": log_prior[None, :, :]},
            }
        )
        table: Any = azs_any.psense_summary(tree, round_to=15)
        rows = [f"theta[{j}]" for j in range(2)]
        labels = [str(table.iloc[j]["diagnosis"]) for j in range(len(rows))]
        diagnosis = [d if "potential" in d else "ok" for d in labels]
        out.append(
            case(
                f"psense/{name}",
                "psense",
                # The likelihood goes in summed per draw, as power-scaling takes it: the fixture stays small.
                [theta, log_prior, ll.sum(axis=1)],
                {
                    "prior": np.array([float(table.iloc[j]["prior"]) for j in range(2)]),
                    "likelihood": np.array([float(table.iloc[j]["likelihood"]) for j in range(2)]),
                    "diagnosis": diagnosis,
                },
                rtol=1e-8,
                # A distance near zero is the square root of a difference of two nearly equal sums, so a sensitivity
                # carries an absolute error of about 1e-9 (the weights themselves agree to 1e-15).
                atol=1e-8,
            )
        )
    return out


class NormalSeries(azs.SamplingWrapper):  # type: ignore[misc]
    """A normal series with an unknown level, refitted exactly from the same standard normals at every origin."""

    def __init__(self, y: FloatArray, z: FloatArray) -> None:
        super().__init__(model=None)
        self.y = y
        self.z = z

    def draws(self, train: FloatArray) -> FloatArray:
        precision = train.size + 0.01
        return np.asarray(train.sum() / precision + self.z / np.sqrt(precision))

    def sel_observations(self, idx: npt.NDArray[np.int_]) -> tuple[FloatArray, FloatArray]:
        keep = np.setdiff1d(np.arange(self.y.size), np.asarray(idx))
        return self.y[keep], self.y[np.asarray(idx)]

    def sample(self, modified_observed_data: FloatArray) -> FloatArray:
        return self.draws(modified_observed_data)

    def get_inference_data(self, fitted_model: FloatArray) -> object:
        return azb_any.from_dict({"posterior": {"mu": fitted_model[None, :]}})

    def log_likelihood__i(self, excluded_obs: FloatArray, idata__i: xr.DataTree) -> object:
        mu = np.asarray(idata__i["posterior"]["mu"].values)
        ll = np.asarray(norm.logpdf(excluded_obs[None, None, :], mu[..., None], 1.0))
        return xr.DataArray(ll, dims=["chain", "draw", "time"])


def lfo_cases() -> list[Case]:
    g = rng(44)
    out: list[Case] = []
    t, s = 40, 400
    y = g.normal(0.0, 1.0, size=t)
    # The level jumps halfway: the weights of the approximation degenerate and it has to refit.
    y[t // 2 :] += 2.5
    z = g.normal(size=s)
    wrapper = NormalSeries(y, z)
    full = np.asarray(norm.logpdf(y[None, :], wrapper.draws(y)[:, None], 1.0))
    tree: Any = azb_any.from_dict(
        {"posterior": {"mu": wrapper.draws(y)[None, :]}, "log_likelihood": {"y": full[None, :, :]}},
        dims={"y": ["time"]},
    )
    first = 10
    for method, horizon in [("exact", 1), ("approx", 1), ("approx", 3)]:
        r: Any = azs_any.lfo_cv(
            tree, wrapper, min_observations=first, forecast_horizon=horizon, method=method, pointwise=True
        )
        k = None if method == "exact" else np.asarray(r.pareto_k.values, dtype=np.float64)
        out.append(
            case(
                f"lfo/{method}{horizon}",
                "lfo",
                [y, z],
                {
                    "estimate": np.array([float(r.elpd), float(r.se), float(r.p)]),
                    "pointwise": np.asarray(r.elpd_i.values, dtype=np.float64),
                    "paretoK": np.zeros(0) if k is None else np.nan_to_num(k, nan=-99.0),
                    "refits": np.asarray(r.refits, dtype=np.int32),
                },
                rtol=1e-10,
                atol=1e-12,
                method=method,
                horizon=horizon,
                minObservations=first,
            )
        )
    return out


def cases() -> list[Case]:
    return pit_cases() + r2_cases() + psense_cases() + lfo_cases()
