"""approximateKernelRidge against scikit-learn: the Nystroem map with every row a landmark, then Ridge.

With all n rows as landmarks the Nystroem features have the Gram matrix as their inner products, so ridge regression
on them is kernel ridge regression: the predictions equal those of `KernelRidge` (asserted here to 1e-7 for the cases
without an intercept) and do not depend on the order the landmarks come in. The random Fourier maps draw their
frequencies from omai's own keys, so they have no scikit-learn counterpart to compare with; their approximation of
exact kernel ridge is a bound of `ridgeGap`, checked in the unit tests.
"""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng, uniform
from sklearn.kernel_approximation import Nystroem
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def kernel_ridge(alpha: float, gamma: float) -> KernelRidge:
    """`KernelRidge` with an RBF kernel; scikit-learn takes numbers here and its stubs declare other types."""
    params: dict[str, Any] = {"alpha": alpha, "kernel": "rbf", "gamma": gamma}
    return KernelRidge(**params)


def cases() -> list[Case]:
    g = rng(31)
    n = 24
    x = uniform(g, (n, 2), -2.0, 2.0)
    y = np.sin(1.5 * x[:, 0]) + 0.5 * np.cos(2.0 * x[:, 1]) + 0.1 * g.normal(size=n)
    xt = uniform(g, (10, 2), -2.0, 2.0)
    out: list[Case] = []
    for gamma, alpha, fit_intercept in [(0.4, 0.3, False), (0.4, 0.05, True), (0.8, 1.0, False)]:
        ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n, random_state=0).fit(x)
        ridge = Ridge(alpha=alpha, fit_intercept=fit_intercept).fit(ny.transform(x), y)
        predicted = ridge.predict(ny.transform(xt))
        if not fit_intercept:
            krr = kernel_ridge(alpha, gamma)
            exact = krr.fit(x, y).predict(xt)
            assert float(np.max(np.abs(exact - predicted))) < 1e-7
        out.append(
            case(
                f"nystroem-all-g{gamma}-a{alpha}-{fit_intercept}",
                "approximateRidge",
                [x, y, xt],
                {"predict": predicted, "fitted": ridge.predict(ny.transform(x))},
                rtol=1e-6,
                atol=1e-7,
                gamma=gamma,
                alpha=alpha,
                fitIntercept=fit_intercept,
            )
        )
    return out
