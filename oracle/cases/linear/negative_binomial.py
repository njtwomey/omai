"""Negative binomial (NB2) regression against statsmodels: the dispersion estimated by maximum likelihood
(`discrete_model.NegativeBinomial`, BFGS) and fixed (`GLM` with the NegativeBinomial family). Coefficients,
intercept, dispersion and log-likelihood."""

import numpy as np
import statsmodels
import statsmodels.api as sm
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.discrete.discrete_model import NegativeBinomial

REFERENCE: dict[str, str] = {"statsmodels": statsmodels.__version__}


def cases() -> list[Case]:
    g = rng(2013)
    n = 150
    x = g.normal(size=(n, 2))
    mu = np.exp(0.5 + x @ np.array([0.6, -0.4]))
    alpha = 0.7
    y = g.negative_binomial(1.0 / alpha, 1.0 / (1.0 + alpha * mu)).astype(np.float64)
    exog = sm.add_constant(x)
    out: list[Case] = []
    mle = NegativeBinomial(y, exog, loglike_method="nb2").fit(method="bfgs", maxiter=2000, gtol=1e-10, disp=False)
    p = np.asarray(mle.params, dtype=np.float64)
    out.append(
        case(
            "nb2/mle",
            "nb",
            [x, y],
            {
                "coef": p[1:3],
                "intercept": np.asarray(p[0]),
                "alpha": np.asarray(p[3]),
                "logLik": np.asarray(float(mle.llf)),
            },
            rtol=1e-5,
            atol=1e-7,
            alpha="mle",
        )
    )
    for fixed in [0.3, 1.5]:
        glm = sm.GLM(y, exog, family=sm.families.NegativeBinomial(alpha=fixed)).fit(tol=1e-12, maxiter=200)
        q = np.asarray(glm.params, dtype=np.float64)
        out.append(
            case(
                f"nb2/fixed/{fixed:g}",
                "nb",
                [x, y],
                {"coef": q[1:], "intercept": np.asarray(q[0]), "logLik": np.asarray(float(glm.llf))},
                rtol=1e-7,
                atol=1e-9,
                alpha=fixed,
            )
        )
    return out
