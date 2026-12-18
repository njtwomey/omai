"""The t-SNE estimator from the data against scikit-learn's own stages, chained as `TSNE._fit` chains them.

The existing fixture of this folder (tsne.py) checks the pieces: the joint probabilities, the objective and its
gradient, and the gradient descent from a given start. This one fits the estimator from the data, so that the glue is
checked too: the perplexity calibration, the PCA start scaled to a standard deviation of 1e-4 in the first column, the
learning rate `max(n / exaggeration / 4, 50)` of `"auto"`, the degrees of freedom `max(components - 1, 1)` of the
Student-t kernel, and the two stages of the descent (exaggerated P with momentum 0.5, then P with momentum 0.8).

The run is short on purpose. From the near-collapsed PCA start, t-SNE amplifies a perturbation enormously: in
scikit-learn itself a change of 1e-12 in the start moves the final embedding of this kind of dataset by a fifth of its
size within 300 iterations (and by 1e-2 with no exaggeration at all), and the single-precision perplexity search of
scikit-learn is a larger perturbation than that. So a full-length fit cannot be compared element by element with
anything, and 50 iterations (3 exaggerated, the shortest the estimator allows) are compared instead, where the
amplification of the single-precision perplexity search is still below 1e-5. The embedding is compared up to the sign
of each axis, which the objective does not fix. The long-run behaviour is checked
on what is stable, in embeddings.py.
"""

import importlib
from importlib.metadata import version
from typing import Any

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, sign_fixed
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

REFERENCE: dict[str, str] = {"scikit-learn": version("scikit-learn"), "numpy": np.__version__}

T: Any = importlib.import_module("sklearn.manifold._t_sne")


def data() -> FloatArray:
    g = rng(61)
    return np.concatenate([g.normal(0, 1, (14, 4)), g.normal(4, 1, (14, 4)), g.normal(-4, 0.5, (12, 4))])


def descent(
    x: FloatArray,
    perplexity: float,
    exaggeration: float,
    rate: float | None,
    dims: int,
    exaggeration_iter: int,
    max_iter: int,
) -> tuple[FloatArray, float]:
    n = x.shape[0]
    scores = np.asarray(PCA(n_components=dims, svd_solver="full").fit_transform(x), dtype=np.float64)
    start = scores / np.std(scores[:, 0]) * 1e-4
    p = T._joint_probabilities(pairwise_distances(x, squared=True), perplexity, 0)
    learning_rate = max(n / exaggeration / 4.0, 50.0) if rate is None else rate
    dof = max(dims - 1, 1)
    common: dict[str, Any] = {
        "n_iter_check": 1,
        "min_grad_norm": 0.0,
        "learning_rate": learning_rate,
        "verbose": 0,
        "kwargs": {"skip_num_points": 0},
        "n_iter_without_progress": 10**6,
    }
    params, _, i = T._gradient_descent(
        T._kl_divergence,
        start.ravel(),
        it=0,
        max_iter=exaggeration_iter,
        momentum=0.5,
        args=[p * exaggeration, dof, n, dims],
        **common,
    )
    params, error, _ = T._gradient_descent(
        T._kl_divergence, params, it=i + 1, max_iter=max_iter, momentum=0.8, args=[p, dof, n, dims], **common
    )
    return np.asarray(params, dtype=np.float64).reshape(n, dims), float(error)


def cases() -> list[Case]:
    x = data()
    out: list[Case] = []
    setups: list[tuple[str, dict[str, Any]]] = [
        ("auto-rate", {"perplexity": 7.0, "exaggeration": 12.0, "dims": 2}),
        ("perplexity-10", {"perplexity": 10.0, "exaggeration": 12.0, "dims": 2}),
        ("three-dimensions", {"perplexity": 7.0, "exaggeration": 12.0, "dims": 3, "rate": 100.0}),
    ]
    for name, setup in setups:
        embedding, kl = descent(
            x,
            setup["perplexity"],
            setup["exaggeration"],
            setup.get("rate"),
            setup["dims"],
            exaggeration_iter=3,
            max_iter=50,
        )
        out.append(
            case(
                f"short/{name}",
                "fit",
                [x],
                {"embedding": sign_fixed(embedding), "kl": np.asarray([kl])},
                rtol=1e-5,
                atol=1e-4,
                exaggeration_iter=3,
                max_iter=50,
                **setup,
            )
        )
    return out
