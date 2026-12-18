"""The Bayesian Gaussian mixture estimator (`bayesianGaussianMixture`) fitted from its own k-means start against
scikit-learn's BayesianGaussianMixture, compared at the fixed point of the variational updates.

The two start from different k-means runs, so they are compared where the start no longer matters: three well separated
clusters fitted with five components and a small Dirichlet concentration, so that two components switch off. With the
Dirichlet-distribution prior every seed of scikit-learn reaches the same lower bound to 1e-13, and the estimator must
reach it too. The components are put in a canonical order (the active ones by the first coordinate of their mean, then
the switched-off ones by weight) so that weights, means, covariances (as full matrices), degrees of freedom, mean
precisions, concentrations, the predicted labels and responsibilities of held-out points, `score_samples` and `score`
can be compared. The lower bound is checked by the algorithm's own golden test (`variational`), which fixes the
start."""

import warnings

import numpy as np
import sklearn
from cases.mixture.variational import as_full
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import BayesianGaussianMixture

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}

COMPONENTS = 5
ACTIVE = 3
CONCENTRATION = 0.01


def canonical_order(weights: FloatArray, means: FloatArray) -> list[int]:
    """The active components by the first coordinate of the mean, then the others by decreasing weight."""
    by_weight = [int(i) for i in np.argsort(-weights, kind="stable")]
    active = sorted(by_weight[:ACTIVE], key=lambda i: float(means[i, 0]))
    return active + by_weight[ACTIVE:]


def cases() -> list[Case]:
    g = rng(31)
    centres = np.array([[-4.0, 0.0], [4.0, 1.0], [0.0, 5.0]])
    x = np.concatenate([c + g.normal(scale=[0.6, 0.9], size=(30, 2)) for c in centres])
    held = g.uniform(-6.0, 6.0, size=(12, 2))
    out: list[Case] = []
    # The Dirichlet-process prior breaks a stick in the order of the components, so its fixed point depends on the
    # order of the start: it is checked from given responsibilities in the `variational` cases.
    for prior_type in ["dirichlet_distribution"]:
        for covariance_type in ["full", "tied", "diag", "spherical"]:
            model = BayesianGaussianMixture(
                n_components=COMPONENTS,
                covariance_type=covariance_type,
                weight_concentration_prior_type=prior_type,
                weight_concentration_prior=CONCENTRATION,
                max_iter=5000,
                tol=1e-12,
                random_state=0,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(x)
            order = canonical_order(model.weights_, model.means_)
            rank = np.argsort(order)
            concentration = (
                np.stack(model.weight_concentration_)[:, order]
                if prior_type == "dirichlet_process"
                else np.asarray(model.weight_concentration_)[order]
            )
            out.append(
                case(
                    f"{prior_type}/{covariance_type}",
                    "bayesianMixture",
                    [x, held],
                    {
                        "weights": model.weights_[order],
                        "means": model.means_[order],
                        "covariances": as_full(model.covariances_, covariance_type, COMPONENTS, x.shape[1])[order],
                        "degreesOfFreedom": np.broadcast_to(model.degrees_of_freedom_, (COMPONENTS,))[order],
                        "meanPrecision": model.mean_precision_[order],
                        "concentration": concentration,
                        "labels": rank[model.predict(held)].astype(np.float64),
                        "predictProba": model.predict_proba(held)[:, order],
                        "scoreSamples": model.score_samples(held),
                        "score": np.array(float(model.score(held))),
                    },
                    rtol=1e-6,
                    atol=1e-8,
                    covarianceType=covariance_type,
                    weightPrior=prior_type,
                    concentration=CONCENTRATION,
                    components=COMPONENTS,
                    active=ACTIVE,
                )
            )
    return out
