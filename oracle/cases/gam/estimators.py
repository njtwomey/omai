"""The generalised additive model estimators against a smoothing spline written out in numpy and scipy.

pyGAM and mgcv are not in the oracle's environment, and the bases of statsmodels differ from the estimator's own, so
the fits are compared on a model whose answer does not depend on the basis. With one smooth term whose basis has a knot
at every distinct covariate value (the cubic regression spline with k equal to the number of rows), the model is the
natural cubic smoothing spline: the fitted values g at the knots minimise the penalised deviance
D(g) + lambda g' K g, with K = D' B^-1 D the Green and Silverman matrix of the integrated squared second derivative.
For the Gaussian family this is what `scipy.interpolate.make_smoothing_spline` computes (asserted here), at the given
lambda or at the minimiser of the generalised cross-validation score. The other families are fitted by penalised
iteratively reweighted least squares on the same K, to convergence, written out here. Each case gives the linear
predictor, the fitted mean, the effective degrees of freedom (the trace of the influence matrix) and the deviance.
The classifier is the binomial case with its class probabilities and decision function.
"""

from importlib.metadata import version

import numpy as np
import scipy
from cases.gam._spline import penalised_irls, roughness
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import minimize_scalar

REFERENCE: dict[str, str] = {
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "scikit-learn": version("scikit-learn"),
}


def gaussian_fit(y: FloatArray, k: FloatArray, lam: float) -> tuple[FloatArray, float]:
    """The fitted values and the trace of the smoother matrix (I + lam K)^-1."""
    smoother = np.linalg.inv(np.eye(len(y)) + lam * k)
    return np.asarray(smoother @ y, dtype=np.float64), float(np.trace(smoother))


def gcv_lambda(y: FloatArray, k: FloatArray) -> float:
    """The smoothing parameter minimising n RSS / (n - edf)^2."""
    n = len(y)

    def score(log_lam: float) -> float:
        fitted, edf = gaussian_fit(y, k, float(np.exp(log_lam)))
        return float(n * np.sum((y - fitted) ** 2) / (n - edf) ** 2)

    grid = np.arange(-14.0, 6.0, 0.25)
    best = float(grid[int(np.argmin([score(v) for v in grid]))])
    refined = minimize_scalar(score, bounds=(best - 0.25, best + 0.25), method="bounded", options={"xatol": 1e-10})
    return float(np.exp(refined.x))


def cases() -> list[Case]:
    g = rng(404)
    n = 32
    # A jittered grid: no two rows nearly tie, which would make the roughness matrix badly conditioned.
    x = (np.arange(n) + 0.5 + 0.6 * (g.uniform(size=n) - 0.5)) / n
    k = roughness(x)
    truth = np.sin(5.0 * x)
    out: list[Case] = []

    y = truth + 0.25 * g.normal(size=n)
    for lam in (1e-4, 1e-2, 1.0):
        fitted, edf = gaussian_fit(y, k, lam)
        assert np.allclose(fitted, make_smoothing_spline(x, y, lam=lam)(x), rtol=1e-7, atol=1e-9)
        out.append(
            case(
                f"gaussian/fixed/{lam}",
                "regressor",
                [x[:, None], y],
                {
                    "eta": fitted,
                    "mean": fitted,
                    "edf": np.asarray([edf]),
                    "deviance": np.asarray([float(np.sum((y - fitted) ** 2))]),
                },
                rtol=1e-6,
                atol=1e-8,
                family="gaussian",
                method="fixed",
                lam=lam,
            )
        )
    lam = gcv_lambda(y, k)
    fitted, edf = gaussian_fit(y, k, lam)
    # scipy stops its own search for the minimum early, so it is within its tolerance of this exact minimiser.
    assert np.allclose(fitted, make_smoothing_spline(x, y)(x), rtol=0.0, atol=5e-4)
    out.append(
        case(
            "gaussian/gcv",
            "regressor",
            [x[:, None], y],
            {"eta": fitted, "mean": fitted, "edf": np.asarray([edf]), "lambda": np.asarray([lam])},
            rtol=1e-4,
            atol=1e-5,
            family="gaussian",
            method="gcv",
            lam=lam,
        )
    )

    counts = g.poisson(np.exp(0.6 + 0.8 * np.sin(5.0 * x))).astype(np.float64)
    weights = np.exp(0.3 + 0.7 * np.cos(4.0 * x))
    positive = g.gamma(shape=5.0, scale=weights / 5.0)
    flips = (g.uniform(size=n) < 1.0 / (1.0 + np.exp(-2.0 * np.cos(4.0 * x)))).astype(np.float64)
    for family, response, lams in [
        ("poisson", counts, (1e-3, 0.05)),
        ("gamma", positive, (1e-2,)),
        ("binomial", flips, (1e-3, 0.05)),
    ]:
        for lam in lams:
            eta, mu, edf, dev = penalised_irls(family, response, k, lam)
            expected = {"eta": eta, "mean": mu, "edf": np.asarray([edf]), "deviance": np.asarray([dev])}
            out.append(
                case(
                    f"{family}/fixed/{lam}",
                    "regressor",
                    [x[:, None], response],
                    expected,
                    # Fisher scoring on the log-link gamma model converges linearly, so the two stop 1e-6 apart.
                    rtol=1e-5 if family == "gamma" else 1e-6,
                    atol=1e-8,
                    family=family,
                    method="fixed",
                    lam=lam,
                )
            )
            if family == "binomial":
                out.append(
                    case(
                        f"binomial/classifier/{lam}",
                        "classifier",
                        [x[:, None], response],
                        {
                            "proba": np.stack([1.0 - mu, mu], axis=1),
                            "decision": eta,
                            "predicted": (mu > 0.5).astype(np.float64),
                        },
                        rtol=1e-6,
                        atol=1e-8,
                        lam=lam,
                    )
                )
    return out
