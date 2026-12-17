"""Trees under monotonic constraints against scikit-learn's `monotonic_cst`: the grown arrays and predictions of
regression trees (squared and absolute error, Friedman's MSE, best-first growth) and of two-class classifiers, on data
whose shape disagrees with the constraints, so that cuts are refused and node values are brought within bounds."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def arrays(model: DecisionTreeClassifier | DecisionTreeRegressor) -> dict[str, FloatArray]:
    """A fitted tree's arrays as floats, in the layout the engine stores."""
    t = model.tree_
    value = t.value[:, 0, :]
    value = value / value.sum(axis=1, keepdims=True) if value.shape[1] > 1 else value
    return {
        "feature": t.feature.astype(np.float64),
        "threshold": t.threshold,
        "left": t.children_left.astype(np.float64),
        "right": t.children_right.astype(np.float64),
        "impurity": t.impurity,
        "nSamples": t.n_node_samples.astype(np.float64),
        "value": value,
    }


def cases() -> list[Case]:
    g = rng(91)
    n = 200
    # scikit-learn's trees work on float32 features: start from float32-representable values.
    x = g.normal(size=(n, 3)).astype(np.float32).astype(np.float64)
    t = np.sin(2 * x[:, 0]) + x[:, 1] + 0.5 * x[:, 2] + 0.2 * g.normal(size=n)
    y = (t + 0.3 * g.normal(size=n) > 0.3).astype(np.float64)
    out: list[Case] = []
    settings: list[tuple[str, str, list[int], int, int | None]] = [
        ("squared_error", "squared_error", [1, 0, 0], 5, None),
        ("against", "squared_error", [1, -1, 0], 4, None),
        ("friedman_mse", "friedman_mse", [1, 1, -1], 4, None),
        ("absolute_error", "absolute_error", [1, 0, 0], 4, None),
        ("best-first", "squared_error", [1, 1, 0], 6, 9),
    ]
    for name, criterion, monotonic, depth, leaves in settings:
        r = DecisionTreeRegressor(
            criterion=criterion,  # pyright: ignore[reportArgumentType]
            max_depth=depth,
            max_leaf_nodes=leaves,
            min_samples_leaf=4,
            monotonic_cst=monotonic,
            random_state=0,
        ).fit(x, t)
        out.append(
            case(
                f"regressor/{name}",
                "regressor",
                [x, t],
                {**arrays(r), "predict": r.predict(x[:8])},
                rtol=1e-9,
                atol=1e-12,
                criterion=criterion,
                monotonic=monotonic,
                maxDepth=depth,
                minSamplesLeaf=4,
                **({} if leaves is None else {"maxLeafNodes": leaves}),
            )
        )
    for name, criterion, monotonic in [("gini", "gini", [1, 0, 0]), ("entropy", "entropy", [1, -1, 1])]:
        c = DecisionTreeClassifier(
            criterion=criterion,  # pyright: ignore[reportArgumentType]
            max_depth=5,
            min_samples_leaf=4,
            monotonic_cst=monotonic,
            random_state=0,
        ).fit(x, y)
        out.append(
            case(
                f"classifier/{name}",
                "classifier",
                [x, y],
                {**arrays(c), "proba": c.predict_proba(x[:8])},
                rtol=1e-9,
                atol=1e-12,
                criterion=criterion,
                monotonic=monotonic,
                maxDepth=5,
                minSamplesLeaf=4,
            )
        )
    return out
