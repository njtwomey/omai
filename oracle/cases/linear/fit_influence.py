"""What a linear fit reports about its rows (residuals, leverage, studentised residuals, Cook's distance) against
statsmodels: ``OLSInfluence`` for ordinary and weighted least squares, ``GLMInfluence`` for Poisson (with an exposure),
binomial, gamma and negative binomial fits."""

import numpy as np
import statsmodels
import statsmodels.api as sm
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from statsmodels.stats.outliers_influence import OLSInfluence

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def influence_of(
    residuals: FloatArray, leverage: FloatArray, studentised: FloatArray, cooks: FloatArray
) -> dict[str, FloatArray]:
    """The four per-row outputs of a case."""
    return {
        "residuals": np.asarray(residuals, dtype=np.float64),
        "leverage": np.asarray(leverage, dtype=np.float64),
        "studentised": np.asarray(studentised, dtype=np.float64),
        "cooks": np.asarray(cooks, dtype=np.float64),
    }


def cases() -> list[Case]:
    g = rng(211)
    n = 40
    x = g.normal(size=(n, 2))
    design = sm.add_constant(x)
    y = 1.5 + 2.0 * x[:, 0] - x[:, 1] + g.normal(size=n)
    # A row far out with a wrong target: high leverage and a large Cook's distance.
    x[0] = [4.0, -3.5]
    design = sm.add_constant(x)
    y[0] = -4.0
    weights = g.uniform(0.2, 2.0, size=n)
    out: list[Case] = []
    ols = sm.OLS(y, design).fit()
    least = OLSInfluence(ols)
    out.append(
        case(
            "gaussian/ols",
            "linear",
            [x, y, np.ones(n)],
            influence_of(
                y - ols.predict(design),
                # statsmodels declares these as cached properties, which the type checker does not read as arrays.
                np.asarray(least.hat_matrix_diag, dtype=np.float64),  # pyright: ignore[reportArgumentType]
                np.asarray(least.resid_studentized_internal, dtype=np.float64),  # pyright: ignore[reportArgumentType]
                np.asarray(least.cooks_distance[0], dtype=np.float64),  # pyright: ignore[reportIndexIssue]
            ),
            rtol=1e-8,
            atol=1e-10,
            family="gaussian",
        )
    )
    rate = np.exp(0.3 + 0.5 * x[:, 0] * 0.6 - 0.2 * x[:, 1])
    exposure = g.uniform(0.5, 3.0, size=n)
    counts = g.poisson(rate * exposure).astype(np.float64)
    labels = (g.uniform(size=n) < 1 / (1 + np.exp(-(0.8 * x[:, 0] - 0.5 * x[:, 1])))).astype(np.float64)
    labels[0] = 1.0
    positive = g.gamma(3.0, rate / 3.0)
    log_link = sm.families.links.Log()
    # Weighted least squares through the GLM: statsmodels' ``OLSInfluence`` multiplies the unweighted rows by the
    # weighted pseudo-inverse, so its "leverages" of a weighted fit are not the hat diagonal and do not sum to the rank.
    glms: list[tuple[str, str, FloatArray, sm.families.Family, FloatArray | None, float]] = [
        ("weighted", "gaussian", y, sm.families.Gaussian(), None, 0.0),
        ("poisson", "poisson", counts, sm.families.Poisson(), np.log(exposure), 0.0),
        ("binomial", "binomial", labels, sm.families.Binomial(), None, 0.0),
        ("gamma", "gamma", positive, sm.families.Gamma(link=log_link), None, 0.0),
        ("negative_binomial", "negative-binomial", counts, sm.families.NegativeBinomial(alpha=0.7), None, 0.7),
    ]
    for name, family, target, law, offset, alpha in glms:
        w = weights if name == "weighted" else np.ones(n)
        model = sm.GLM(target, design, family=law, offset=offset, var_weights=w)
        result = model.fit(tol=1e-14, maxiter=200)
        infl = result.get_influence(observed=False)
        out.append(
            case(
                f"glm/{name}",
                "linear",
                [x, target, w] + ([] if offset is None else [offset]),
                influence_of(
                    result.resid_response,
                    infl.hat_matrix_diag,
                    infl.resid_studentized,
                    infl.cooks_distance[0],
                ),
                rtol=1e-6,
                atol=1e-8,
                family=family,
                nbAlpha=alpha,
            )
        )
    return out
