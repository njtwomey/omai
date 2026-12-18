"""Boosting under constraints and on categories against scikit-learn: histogram boosting with `monotonic_cst`,
`interaction_cst` and native categorical features (with missing values, rare categories and both losses of
classification and regression), numeric features with missing values, and exact boosting with monotonic constraints
against the same loop written with scikit-learn's monotonic trees (its own `GradientBoostingRegressor` takes no
constraint)."""

from typing import TypedDict

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


class Options(TypedDict, total=False):
    """The constraints of one case, under scikit-learn's names."""

    monotonic_cst: list[int]
    interaction_cst: list[list[int]]
    categorical_features: list[int]
    l2_regularization: float


def names(options: Options) -> dict[str, object]:
    """The same constraints as the engine names them."""
    out: dict[str, object] = {"l2": options.get("l2_regularization", 0.0)}
    if "monotonic_cst" in options:
        out["monotonic"] = options["monotonic_cst"]
    if "interaction_cst" in options:
        out["interactions"] = options["interaction_cst"]
    if "categorical_features" in options:
        out["categorical"] = options["categorical_features"]
    return out


def cases() -> list[Case]:
    g = rng(83)
    n = 300
    x = g.normal(size=(n, 4)).astype(np.float32).astype(np.float64)
    # The shape disagrees with a monotonic constraint on the first two features.
    t = np.sin(2 * x[:, 0]) + 0.6 * x[:, 1] + x[:, 2] * x[:, 3] + 0.2 * g.normal(size=n)
    codes = x.copy()
    codes[:, 0] = g.integers(0, 9, size=n)
    codes[:, 1] = g.integers(0, 5, size=n)
    # Two categories too rare to take part in the ordering.
    codes[:4, 0] = 9
    codes[4:7, 0] = 10
    effect = g.normal(size=11)
    ct = effect[codes[:, 0].astype(np.int64)] + 0.4 * codes[:, 1] * (x[:, 2] > 0) + x[:, 3] + 0.2 * g.normal(size=n)
    holed = codes.copy()
    holed[g.uniform(size=holed.shape) < 0.1] = np.nan
    numeric_holed = x.copy()
    numeric_holed[g.uniform(size=x.shape) < 0.15] = np.nan
    # Targets that depend on whether a value is there: the split of present from missing is the one to find.
    gap = np.where(np.isnan(numeric_holed[:, 0]), 3.0, 0.0) + 0.5 * x[:, 1] + 0.1 * g.normal(size=n)
    common = {"max_iter": 10, "learning_rate": 0.2, "max_leaf_nodes": 8, "min_samples_leaf": 5, "early_stopping": False}
    out: list[Case] = []
    regressions: list[tuple[str, FloatArray, FloatArray, Options]] = [
        ("monotonic", x, t, {"monotonic_cst": [1, -1, 0, 0]}),
        ("monotonic_l2", x, t, {"monotonic_cst": [1, 1, 0, -1], "l2_regularization": 1.5}),
        ("monotonic_missing", numeric_holed, t, {"monotonic_cst": [1, -1, 0, 0]}),
        ("interactions", x, t, {"interaction_cst": [[0, 1], [2, 3]]}),
        ("interactions_rest", x, t, {"interaction_cst": [[2, 3]]}),
        ("categorical", codes, ct, {"categorical_features": [0, 1]}),
        ("categorical_missing", holed, ct, {"categorical_features": [0, 1]}),
        ("categorical_monotonic", codes, ct, {"categorical_features": [0, 1], "monotonic_cst": [0, 0, 0, 1]}),
        ("missing_apart", numeric_holed, gap, {}),
    ]
    # More distinct values than bins, at a size where ranks fall on whole numbers: the binning's own arithmetic.
    wide = g.normal(size=(510, 2))
    regressions.append(("percentile_bins", wide, np.sin(3 * wide[:, 0]) + wide[:, 1], {}))
    queries: FloatArray
    for name, xs, y, options in regressions:
        r = HistGradientBoostingRegressor(random_state=0, **common, **options).fit(xs, y)  # pyright: ignore[reportArgumentType, reportUnknownVariableType]
        queries = xs[:12]
        out.append(
            case(
                f"hist_regressor/{name}",
                "hist_regressor",
                [xs, y, queries],
                {"staged": np.array(list(r.staged_predict(queries)))},
                rtol=1e-8,
                atol=1e-9,
                **names(options),
            )
        )
    robust: list[tuple[str, dict[str, object], dict[str, object]]] = [
        ("absolute_error", {"loss": "absolute_error"}, {"loss": "absolute_error"}),
        ("quantile", {"loss": "quantile", "quantile": 0.8}, {"loss": "quantile", "alpha": 0.8}),
    ]
    for name, theirs, ours in robust:
        r = HistGradientBoostingRegressor(random_state=0, **common, **theirs).fit(x, t)  # pyright: ignore[reportArgumentType, reportUnknownVariableType]
        out.append(
            case(
                f"hist_regressor/{name}",
                "hist_regressor",
                [x, t, x[:12]],
                {"staged": np.array(list(r.staged_predict(x[:12])))},
                rtol=1e-8,
                atol=1e-9,
                l2=0.0,
                **ours,
            )
        )
    labels = (ct + 0.5 * g.normal(size=n) > 0).astype(np.float64)
    two = (t + 0.5 * g.normal(size=n) > 0).astype(np.float64)
    classifications: list[tuple[str, FloatArray, FloatArray, Options]] = [
        ("monotonic", x, two, {"monotonic_cst": [1, -1, 0, 0]}),
        ("categorical", holed, labels, {"categorical_features": [0, 1]}),
        ("interactions", x, two, {"interaction_cst": [[0], [1], [2, 3]]}),
    ]
    for name, xs, y, options in classifications:
        c = HistGradientBoostingClassifier(random_state=0, **common, **options).fit(xs, y)  # pyright: ignore[reportArgumentType]
        queries = xs[:12]
        out.append(
            case(
                f"hist_classifier/{name}",
                "hist_classifier",
                [xs, y, queries],
                {"proba": c.predict_proba(queries), "decision": np.asarray(c.decision_function(queries))},
                rtol=1e-8,
                atol=1e-9,
                **names(options),
            )
        )
    # Exact boosting with the squared error: each stage is a monotonic tree on the residuals, its own leaf means.
    monotonic = [1, -1, 0, 0]
    queries = x[:12]
    f = np.full(n, t.mean())
    g_queries = np.full(12, t.mean())
    staged: list[FloatArray] = []
    for _ in range(8):
        stage = DecisionTreeRegressor(max_depth=3, min_samples_leaf=8, monotonic_cst=monotonic, random_state=0)
        stage.fit(x, t - f)
        f = f + 0.3 * np.asarray(stage.predict(x), dtype=np.float64)
        g_queries = g_queries + 0.3 * np.asarray(stage.predict(queries), dtype=np.float64)
        staged.append(g_queries.copy())
    out.append(
        case(
            "exact_regressor/monotonic",
            "exact_regressor",
            [x, t, queries],
            {"staged": np.array(staged)},
            rtol=1e-8,
            atol=1e-9,
            monotonic=monotonic,
        )
    )
    return out
