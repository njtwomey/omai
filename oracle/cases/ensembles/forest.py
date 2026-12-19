"""Random forests and bagging against scikit-learn with every source of randomness switched off (no bootstrap, every
feature at every split, depth-three trees on continuous features, so no split ties): the probabilities or predictions
and the impurity importances (the mean of the trees' normalised importances, normalised again), for a classifier with
three classes and a regressor. With nothing drawn, every tree is the same tree, so the ensemble must equal it."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.ensemble import BaggingClassifier, BaggingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(71)
    n = 90
    # scikit-learn's trees work on float32 features: start from float32-representable values.
    x = g.normal(size=(n, 4)).astype(np.float32).astype(np.float64)
    score = x[:, 0] + 0.6 * x[:, 1] ** 2 - 0.4 * x[:, 2] + 0.3 * g.normal(size=n)
    y = np.digitize(score, [-0.2, 0.8]).astype(np.float64)
    t = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.2 * g.normal(size=n)
    out: list[Case] = []
    # Every feature at every split (the stubs type the classifier's max_features as a string only).
    c = RandomForestClassifier(
        n_estimators=4,
        bootstrap=False,
        max_features=1.0,  # pyright: ignore[reportArgumentType]
        max_depth=3,
        random_state=0,
    )
    c.fit(x, y)
    out.append(
        case(
            "forest/classifier",
            "forestClassifier",
            [x, y],
            {"proba": c.predict_proba(x[:8]), "importances": c.feature_importances_},
            rtol=1e-10,
            atol=1e-12,
            nEstimators=4,
            maxDepth=3,
        )
    )
    r = RandomForestRegressor(n_estimators=4, bootstrap=False, max_features=1.0, max_depth=3, random_state=0)
    r.fit(x, t)
    out.append(
        case(
            "forest/regressor",
            "forestRegressor",
            [x, t],
            {"predict": r.predict(x[:8]), "importances": r.feature_importances_},
            rtol=1e-10,
            atol=1e-12,
            nEstimators=4,
            maxDepth=3,
        )
    )
    bc = BaggingClassifier(
        DecisionTreeClassifier(max_depth=3), n_estimators=3, bootstrap=False, max_samples=1.0, random_state=0
    ).fit(x, y)
    out.append(
        case(
            "bagging/classifier",
            "baggingClassifier",
            [x, y],
            {"proba": bc.predict_proba(x[:8])},
            rtol=1e-10,
            atol=1e-12,
            nEstimators=3,
            maxDepth=3,
        )
    )
    br = BaggingRegressor(
        DecisionTreeRegressor(max_depth=3), n_estimators=3, bootstrap=False, max_samples=1.0, random_state=0
    ).fit(x, t)
    out.append(
        case(
            "bagging/regressor",
            "baggingRegressor",
            [x, t],
            {"predict": br.predict(x[:8])},
            rtol=1e-10,
            atol=1e-12,
            nEstimators=3,
            maxDepth=3,
        )
    )
    return out
