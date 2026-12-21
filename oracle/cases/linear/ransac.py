"""RANSAC regression against scikit-learn's RANSACRegressor: least squares on minimal samples, the inliers of the
sample with the largest consensus set at the median absolute deviation of y (scikit-learn's default threshold), and
least squares refitted on them. The samples are random on both sides, so the outliers sit far off the plane: every
outlier-free sample then finds the same consensus set and the refit is the same."""

from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from sklearn.linear_model import RANSACRegressor

REFERENCE: dict[str, str] = {"sklearn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(1981)
    n = 50
    x = g.normal(size=(n, 2))
    y = 0.5 + x @ np.array([1.5, -2.0]) + 0.1 * g.normal(size=n)
    y[:8] += 25.0 + 5.0 * g.random(8)
    model: Any = RANSACRegressor(random_state=0).fit(x, y)
    threshold = float(np.median(np.abs(y - np.median(y))))
    return [
        case(
            "mad/least-squares",
            "ransac",
            [x, y],
            {
                "coef": np.asarray(model.estimator_.coef_, dtype=np.float64),
                "intercept": np.asarray(float(model.estimator_.intercept_)),
                "inliers": np.asarray(model.inlier_mask_, dtype=np.float64),
                "threshold": np.asarray(threshold),
            },
            rtol=1e-10,
            atol=1e-10,
        )
    ]
