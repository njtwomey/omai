"""The balanced ensembles against imbalanced-learn with the sample fixed: with every class the same size, random
under-sampling keeps every row (in another order), so with the bootstrap off each member sees the whole training set
and nothing random is left. Balanced bagging and the balanced random forest (no replacement, every feature at every
split) over depth-three trees, EasyEnsemble over AdaBoost and RUSBoost, for three classes of 30 rows each, on
float32-representable continuous features (no split ties)."""

import numpy as np
import sklearn
from imblearn import __version__ as imblearn_version
from imblearn.ensemble import (
    BalancedBaggingClassifier,
    BalancedRandomForestClassifier,
    EasyEnsembleClassifier,
    RUSBoostClassifier,
)
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

REFERENCE: dict[str, str] = {"imbalanced-learn": imblearn_version, "scikit-learn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(97)
    n = 90
    # scikit-learn's trees work on float32 features: start from float32-representable values.
    x = g.normal(size=(n, 3)).astype(np.float32).astype(np.float64)
    score = x[:, 0] + 0.5 * x[:, 1] ** 2 + 0.3 * g.normal(size=n)
    # Three classes of exactly 30 rows: the terciles of the score.
    y = np.zeros(n)
    y[np.argsort(score)[30:60]] = 1.0
    y[np.argsort(score)[60:]] = 2.0
    q = x[:8]
    out: list[Case] = []
    bag = BalancedBaggingClassifier(
        DecisionTreeClassifier(max_depth=3), n_estimators=3, bootstrap=False, random_state=0
    ).fit(x, y)
    out.append(case("bagging", "balancedBagging", [x, y], {"proba": bag.predict_proba(q)}, rtol=1e-10, atol=1e-12))
    # Every feature at every split (the stubs type max_features as a string only).
    forest = BalancedRandomForestClassifier(
        n_estimators=3,
        max_depth=3,
        max_features=1.0,  # pyright: ignore[reportArgumentType]
        sampling_strategy="all",
        replacement=False,
        bootstrap=False,
        random_state=0,
    ).fit(x, y)
    out.append(
        case(
            "random-forest",
            "balancedRandomForest",
            [x, y],
            {"proba": forest.predict_proba(q), "importances": forest.feature_importances_},
            rtol=1e-10,
            atol=1e-12,
        )
    )
    easy = EasyEnsembleClassifier(n_estimators=2, estimator=AdaBoostClassifier(n_estimators=5), random_state=0).fit(
        x, y
    )
    out.append(case("easy-ensemble", "easyEnsemble", [x, y], {"proba": easy.predict_proba(q)}, rtol=1e-9, atol=1e-11))
    rus = RUSBoostClassifier(n_estimators=5, random_state=0).fit(x, y)
    out.append(
        case(
            "rusboost",
            "rusBoost",
            [x, y],
            {"proba": rus.predict_proba(q), "weights": rus.estimator_weights_},
            rtol=1e-9,
            atol=1e-11,
        )
    )
    return out
