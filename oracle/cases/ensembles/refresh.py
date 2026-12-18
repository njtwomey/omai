"""Leaf refresh against scikit-learn trees and numpy: the splits come from fitted scikit-learn trees, the routing of new
rows from their decision paths and leaves, and the arithmetic of the new leaf values from numpy.

A tree refit has every node's weighted mean (or class counts), impurity and counts from the new rows. A boosted model's
refresh walks the stages in order: each stage's leaf values come from the new rows' negative gradient at the raw
predictions of the stages already refreshed (the mean residual for the squared error; sum of residuals over the sum of
p (1 - p), times (K - 1) / K for several classes, for the log loss), and the raw predictions are carried forward."""

import numpy as np
import sklearn
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}

Floats = NDArray[np.float64]


def _features(g: np.random.Generator, n: int, shift: float = 0.0) -> Floats:
    """Normal features that scikit-learn's float32 trees read exactly."""
    return (np.asarray(g.normal(size=(n, 3)), dtype=np.float64) + shift).astype(np.float32).astype(np.float64)


def _paths(tree: DecisionTreeRegressor | DecisionTreeClassifier, x: Floats) -> Floats:
    """Which nodes each row passes through, `[rows, nodes]` of 0 and 1."""
    return np.asarray(tree.decision_path(x.astype(np.float32)).toarray(), dtype=np.float64)  # pyright: ignore[reportUnknownMemberType]


def _structure(tree: DecisionTreeRegressor | DecisionTreeClassifier) -> list[Floats]:
    t = tree.tree_
    return [
        np.asarray(t.feature, dtype=np.float64),
        np.asarray(t.threshold, dtype=np.float64),
        np.asarray(t.children_left, dtype=np.float64),
        np.asarray(t.children_right, dtype=np.float64),
    ]


def _refit_regression(g: np.random.Generator) -> Case:
    x = _features(g, 70)
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] + 0.1 * np.asarray(g.normal(size=70))
    tree = DecisionTreeRegressor(max_depth=4, random_state=0).fit(x, y)
    # New rows from another region of the input space, so that some leaves stay empty; weighted.
    fresh = _features(g, 45, shift=0.8)
    target = np.cos(fresh[:, 0]) - fresh[:, 2] + 0.1 * np.asarray(g.normal(size=45))
    weights = np.asarray(g.uniform(0.5, 2.0, size=45), dtype=np.float64)
    old = np.asarray(tree.tree_.value[:, 0, 0], dtype=np.float64)
    paths = _paths(tree, fresh)
    mass = weights @ paths
    first = (weights * target) @ paths
    second = (weights * target**2) @ paths
    reached = mass > 0
    safe = np.where(reached, mass, 1.0)
    mean = first / safe
    value = np.where(reached, mean, old)
    impurity = np.where(reached, second / safe - mean**2, 0.0)
    answer = {
        "value": value,
        "impurity": impurity,
        "nSamples": paths.sum(axis=0),
        "weightedNSamples": mass,
    }
    return case(
        "tree/regression", "refitTree", [*_structure(tree), old, fresh, target, weights], answer, rtol=1e-9, atol=1e-10
    )


def _refit_classification(g: np.random.Generator) -> Case:
    x = _features(g, 80)
    labels = np.digitize(x[:, 0] + 0.5 * x[:, 2], [-0.5, 0.5]).astype(np.float64)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(x, labels)
    fresh = _features(g, 50, shift=0.5)
    classes = np.digitize(fresh[:, 1] - 0.3 * fresh[:, 2], [-0.4, 0.4]).astype(np.float64)
    weights = np.asarray(g.uniform(0.5, 2.0, size=50), dtype=np.float64)
    one_hot = (classes[:, None] == np.arange(3)[None, :]).astype(np.float64)
    paths = _paths(tree, fresh)
    counts = paths.T @ (weights[:, None] * one_hot)
    mass = counts.sum(axis=1)
    reached = mass > 0
    old = np.zeros((paths.shape[1], 3), dtype=np.float64)
    old[:, :] = np.asarray(tree.tree_.value[:, 0, :], dtype=np.float64)
    value = np.where(reached[:, None], counts, old)
    gini = 1.0 - ((counts / np.where(reached, mass, 1.0)[:, None]) ** 2).sum(axis=1)
    answer = {
        "value": value,
        "impurity": np.where(reached, gini, 0.0),
        "nSamples": paths.sum(axis=0),
        "weightedNSamples": mass,
    }
    return case(
        "tree/classification",
        "refitTree",
        [*_structure(tree), old, fresh, classes, weights],
        answer,
        rtol=1e-9,
        atol=1e-10,
    )


def _leaf(rows: Floats, residual: Floats, probability: Floats, classes: int) -> float:
    """The value of a leaf: the mean residual, or Friedman's one-step Newton value for the log loss."""
    if classes == 0:
        return float(np.mean(residual[rows > 0]))
    members = rows > 0
    numerator = float(residual[members].sum())
    if classes > 2:
        numerator *= (classes - 1) / classes
    denominator = float((probability[members] * (1.0 - probability[members])).sum())
    return 0.0 if abs(denominator) < 1e-150 else numerator / denominator


def _boosting(
    name: str,
    trees: list[DecisionTreeRegressor],
    classes: int,
    init: Floats,
    rate: float,
    x: Floats,
    y: Floats,
) -> Case:
    """Refresh stage by stage on x, y: `trees` are stage-major, one per output."""
    k = 1 if classes <= 2 else classes
    n = x.shape[0]
    stages = len(trees) // k
    f = np.tile(init, (n, 1))
    staged = [f.copy()]
    leaf_values: list[Floats] = []
    for m in range(stages):
        if classes == 0:
            residuals = (y - f[:, 0])[:, None]
            probabilities = np.zeros((n, 1))
        elif classes == 2:
            probabilities = 1.0 / (1.0 + np.exp(-f))
            residuals = y[:, None] - probabilities
        else:
            shifted = np.exp(f - f.max(axis=1, keepdims=True))
            probabilities = shifted / shifted.sum(axis=1, keepdims=True)
            residuals = (y[:, None] == np.arange(classes)[None, :]).astype(np.float64) - probabilities
        update = np.zeros_like(f)
        for c in range(k):
            tree = trees[m * k + c]
            leaves = tree.apply(x.astype(np.float32))  # pyright: ignore[reportUnknownMemberType]
            values = np.array(tree.tree_.value[:, 0, 0], dtype=np.float64)
            for leaf in np.unique(leaves):
                rows = (leaves == leaf).astype(np.float64)
                values[leaf] = _leaf(rows, residuals[:, c], probabilities[:, c], classes)
            update[:, c] = values[leaves]
            leaf_values.append(values[tree.tree_.children_left == -1])
        f = f + rate * update
        staged.append(f.copy())
    inputs: list[Floats] = [x, y, np.asarray([t.tree_.node_count for t in trees], dtype=np.float64)]
    inputs += [np.concatenate([np.asarray(t.tree_.feature, dtype=np.float64) for t in trees])]
    inputs += [np.concatenate([np.asarray(t.tree_.threshold, dtype=np.float64) for t in trees])]
    inputs += [np.concatenate([np.asarray(t.tree_.children_left, dtype=np.float64) for t in trees])]
    inputs += [np.concatenate([np.asarray(t.tree_.children_right, dtype=np.float64) for t in trees])]
    inputs += [np.concatenate([np.asarray(t.tree_.value[:, 0, 0], dtype=np.float64) for t in trees])]
    answer = {"staged": np.stack(staged), "leaves": np.concatenate(leaf_values)}
    return case(
        name,
        "refreshBoosting",
        [*inputs, init],
        answer,
        rtol=1e-9,
        atol=1e-10,
        classes=classes,
        learningRate=rate,
    )


def _boosting_cases(g: np.random.Generator) -> list[Case]:
    x = _features(g, 80)
    fresh = _features(g, 60, shift=0.4)
    out: list[Case] = []
    t = np.sin(x[:, 0]) + 0.5 * x[:, 1] + 0.2 * np.asarray(g.normal(size=80))
    regressor = GradientBoostingRegressor(n_estimators=5, max_depth=2, learning_rate=0.3, random_state=0).fit(x, t)
    target = 2.0 * np.sin(fresh[:, 0]) - fresh[:, 1] + 0.2 * np.asarray(g.normal(size=60))
    constant = np.asarray([float(np.mean(t))])
    estimators = [regressor.estimators_[m, 0] for m in range(5)]  # pyright: ignore[reportUnknownMemberType]
    out.append(_boosting("regressor/squared_error", estimators, 0, constant, 0.3, fresh, target))
    for k in (2, 3):
        labels = np.digitize(x[:, 0] + 0.5 * x[:, 2], [0.0] if k == 2 else [-0.5, 0.5]).astype(np.float64)
        classifier = GradientBoostingClassifier(n_estimators=4, max_depth=2, learning_rate=0.5, random_state=0)
        classifier.fit(x, labels)
        new = np.digitize(fresh[:, 1] - 0.5 * fresh[:, 0], [0.0] if k == 2 else [-0.4, 0.4]).astype(np.float64)
        prior = np.asarray([float(np.mean(labels == c)) for c in range(k)])
        init = np.asarray([np.log(prior[1] / prior[0])]) if k == 2 else np.log(prior)
        members = [classifier.estimators_[m, c] for m in range(4) for c in range(1 if k == 2 else k)]  # pyright: ignore[reportUnknownMemberType]
        out.append(_boosting(f"classifier/{k}", members, k, init, 0.5, fresh, new))
    return out


def cases() -> list[Case]:
    g = rng(5401)
    return [_refit_regression(g), _refit_classification(g), *_boosting_cases(g)]
