"""The NIPALS algorithm of PLS regression, PLS canonical and CCA against scikit-learn: weights, loadings and the
correlation of the scores of each component.

The algorithm takes standardised blocks, so the blocks are standardised here (centred, scaled by the standard deviation
with one degree of freedom, as scikit-learn does) and scikit-learn is fitted with `scale=False`. Weights and loadings
carry the same sign convention (the largest weight of x positive); the stored arrays have one row per component.
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.cross_decomposition import CCA, PLSCanonical, PLSRegression

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def standardise(a: FloatArray) -> FloatArray:
    return np.asarray((a - a.mean(axis=0)) / a.std(axis=0, ddof=1), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(17)
    n, p, q = 32, 5, 3
    latent = g.normal(size=(n, 3))
    x = standardise(latent @ g.normal(size=(3, p)) + 0.4 * g.normal(size=(n, p)))
    y = standardise(latent @ g.normal(size=(3, q)) + 0.4 * g.normal(size=(n, q)))
    out: list[Case] = []
    for variant, k in [
        ("regression", 2),
        ("regression", 4),
        ("canonical", 2),
        ("canonical", 3),
        ("cca", 2),
        ("cca", 3),
    ]:
        model: PLSRegression | PLSCanonical | CCA
        if variant == "regression":
            model = PLSRegression(n_components=k, scale=False, tol=1e-13, max_iter=5000)
        elif variant == "canonical":
            model = PLSCanonical(n_components=k, scale=False, tol=1e-13, max_iter=5000)
        else:
            model = CCA(n_components=k, scale=False, tol=1e-13, max_iter=5000)
        model.fit(x, y)
        # The scores of the NIPALS iterations; scikit-learn keeps them public for PLSRegression only, so they are read
        # from the fitted attributes by name.
        attributes = vars(model)
        xs = np.asarray(attributes["_x_scores"])
        ys = np.asarray(attributes["_y_scores"])
        correlations = np.asarray([np.corrcoef(xs[:, c], ys[:, c])[0, 1] for c in range(k)])
        out.append(
            case(
                f"{variant}-{k}",
                "plsAlgorithm",
                [x, y],
                {
                    "xWeights": np.asarray(model.x_weights_).T,
                    "yWeights": np.asarray(model.y_weights_).T,
                    "xLoadings": np.asarray(model.x_loadings_).T,
                    "yLoadings": np.asarray(model.y_loadings_).T,
                    "correlations": correlations,
                },
                rtol=1e-7,
                atol=1e-8,
                variant=variant,
                nComponents=k,
            )
        )
    return out
