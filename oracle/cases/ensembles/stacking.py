"""Voting and stacking against scikit-learn: soft votes (equal and given weights), hard votes, a weighted vote of
regressors, and stacks of classifiers and regressors over out-of-fold predictions (five unshuffled folds, stratified
for the classifier, as scikit-learn takes `cv=5`). The bases are decision trees and Gaussian naive Bayes. The trees'
only randomness is the order they try features in, fixed with `random_state=0` so the fixture is the same on every
run; the features are float32-representable and continuous, so the trees have no split ties."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def classifier_bases() -> list[tuple[str, DecisionTreeClassifier | GaussianNB]]:
    """A stump, a depth-three tree and Gaussian naive Bayes."""
    return [
        ("t1", DecisionTreeClassifier(max_depth=1, random_state=0)),
        ("t3", DecisionTreeClassifier(max_depth=3, random_state=0)),
        ("nb", GaussianNB()),
    ]


def regressor_bases() -> list[tuple[str, DecisionTreeRegressor]]:
    """Trees of depth two and four."""
    return [
        ("a", DecisionTreeRegressor(max_depth=2, random_state=0)),
        ("b", DecisionTreeRegressor(max_depth=4, random_state=0)),
    ]


def cases() -> list[Case]:
    g = rng(83)
    n = 120
    # scikit-learn's trees work on float32 features: start from float32-representable values.
    x = g.normal(size=(n, 4)).astype(np.float32).astype(np.float64)
    score = x[:, 0] + 0.6 * x[:, 1] ** 2 - 0.4 * x[:, 2] + 0.3 * g.normal(size=n)
    y = np.digitize(score, [-0.2, 0.8]).astype(np.float64)
    t = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.2 * g.normal(size=n)
    q = x[:8]
    out: list[Case] = []
    for weights in [None, [1.0, 2.0, 3.0]]:
        soft = VotingClassifier(classifier_bases(), voting="soft", weights=weights).fit(x, y)
        label = "equal" if weights is None else "weighted"
        out.append(
            case(
                f"voting/soft-{label}",
                "votingSoft",
                [x, y],
                {"proba": soft.predict_proba(q), "predict": soft.predict(x)},
                rtol=1e-10,
                atol=1e-12,
                weights=[] if weights is None else weights,
            )
        )
    hard = VotingClassifier(classifier_bases(), voting="hard").fit(x, y)
    out.append(case("voting/hard", "votingHard", [x, y], {"predict": hard.predict(x)}, rtol=0, atol=0))
    vr = VotingRegressor(regressor_bases(), weights=[1.0, 3.0]).fit(x, t)
    out.append(case("voting/regressor", "votingRegressor", [x, t], {"predict": vr.predict(q)}, rtol=1e-10, atol=1e-12))
    sc = StackingClassifier(
        classifier_bases(), final_estimator=DecisionTreeClassifier(max_depth=2, random_state=0), cv=5
    ).fit(x, y)
    out.append(
        case(
            "stacking/classifier",
            "stackingClassifier",
            [x, y],
            {"proba": sc.predict_proba(q), "predict": sc.predict(x)},
            rtol=1e-10,
            atol=1e-12,
        )
    )
    sr = StackingRegressor(
        regressor_bases(), final_estimator=DecisionTreeRegressor(max_depth=2, random_state=0), cv=5
    ).fit(x, t)
    out.append(
        case("stacking/regressor", "stackingRegressor", [x, t], {"predict": sr.predict(q)}, rtol=1e-10, atol=1e-12)
    )
    return out
