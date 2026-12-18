"""The graphical lasso against scikit-learn: precision and covariance at two penalties, tolerances tightened, and the
estimator on rows (`GraphicalLasso`): its location, covariance, precision and, on held-out rows, the squared Mahalanobis
distances and the mean log likelihood."""

from importlib.metadata import version

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.covariance import GraphicalLasso, empirical_covariance, graphical_lasso

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}

TOL = {"rtol": 1e-6, "atol": 1e-8}


def cases() -> list[Case]:
    g = rng(23)
    prec = np.array([[2.0, 0.6, 0, 0], [0.6, 2.0, 0.5, 0], [0, 0.5, 2.0, 0.4], [0, 0, 0.4, 2.0]])
    x = g.multivariate_normal(np.zeros(4), np.linalg.inv(prec), 80)
    s = empirical_covariance(x)
    held = g.multivariate_normal(np.zeros(4), np.linalg.inv(prec), 25)
    out: list[Case] = []
    for alpha in [0.02, 0.1]:
        cov, pre = graphical_lasso(s, alpha, tol=1e-10, enet_tol=1e-12, max_iter=500)
        out.append(case(f"alpha{alpha}/precision", "precision", [s], np.asarray(pre), **TOL, alpha=alpha))
        out.append(case(f"alpha{alpha}/covariance", "covariance", [s], np.asarray(cov), **TOL, alpha=alpha))
        # The estimator (GraphicalLasso on rows): the location, the matrices and the two verbs on held-out rows.
        model = GraphicalLasso(alpha=alpha, tol=1e-10, enet_tol=1e-12, max_iter=500).fit(x)
        for fn, output in [
            ("estimatorLocation", np.asarray(model.location_)),
            ("estimatorCovariance", np.asarray(model.covariance_)),
            ("estimatorPrecision", np.asarray(model.precision_)),
            ("estimatorMahalanobis", np.asarray(model.mahalanobis(held))),
            ("estimatorScore", np.asarray(float(model.score(held)))),
        ]:
            out.append(case(f"alpha{alpha}/{fn}", fn, [x, held], output, **TOL, alpha=alpha))
    return out
