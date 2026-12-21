"""The quantile regression forest (Meinshausen 2006) against scikit-learn's regression tree and numpy's quantiles, with
every source of randomness switched off (no bootstrap, every feature at every split, depth-three trees with leaves of at
least five rows on continuous features, so no split ties). Every tree is then the same tree, the weight of a training
row at a query is one over the size of the leaf they share, and a quantile of the forest is numpy's inverted-CDF
quantile of the responses in the query's leaf (the smallest response whose cumulative weight reaches the level)."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.tree import DecisionTreeRegressor

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}

LEVELS = [0.0, 0.1, 0.25, 0.5, 0.9, 1.0]


def cases() -> list[Case]:
    g = rng(2006)
    n = 90
    # scikit-learn's trees work on float32 features: start from float32-representable values.
    x = g.normal(size=(n, 3)).astype(np.float32).astype(np.float64)
    t = np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.3 * g.normal(size=n)
    q = g.normal(size=(10, 3)).astype(np.float32).astype(np.float64)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=0).fit(x, t)
    leaf_train = tree.apply(x)
    leaf_query = tree.apply(q)
    quantiles = np.array([np.quantile(t[leaf_train == leaf], LEVELS, method="inverted_cdf") for leaf in leaf_query])
    return [
        case(
            "quantile-forest/leaf",
            "quantileForest",
            [x, t, q],
            {"predict": tree.predict(q), "quantiles": quantiles},
            rtol=1e-10,
            atol=1e-12,
            levels=LEVELS,
            nEstimators=3,
            maxDepth=3,
            minSamplesLeaf=5,
        )
    ]
