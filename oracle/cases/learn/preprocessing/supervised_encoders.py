"""The encoders that replace a category by a statistic of the target: leave-one-out means and quantiles against pandas
group statistics (out of fold through scikit-learn's KFold), and the weight of evidence against the log odds of a
statsmodels logistic regression on category indicators."""

import numpy as np
import pandas as pd
import sklearn
import statsmodels
import statsmodels.api as sm
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.model_selection import KFold, StratifiedKFold

REFERENCE: dict[str, str] = {
    "pandas": pd.__version__,
    "scikit-learn": sklearn.__version__,
    "statsmodels": statsmodels.__version__,
}

FOLDS = 4


def quantile_of(codes: FloatArray, y: FloatArray, level: float, smooth: float) -> tuple[dict[float, float], float]:
    """Each category's quantile shrunk towards the overall one, and the overall one."""
    overall = float(np.quantile(y, level))
    values: dict[float, float] = {}
    for category in np.unique(codes):
        inside = y[codes == category]
        shrunk = (inside.size * np.quantile(inside, level) + smooth * overall) / (inside.size + smooth)
        values[float(category)] = float(shrunk)
    return values, overall


def shares_of(codes: FloatArray, y: FloatArray, smooth: float) -> tuple[FloatArray, FloatArray]:
    """The categories present and each one's share of the zeros and of the ones, `[categories, 2]`."""
    table = pd.crosstab(pd.Series(codes), pd.Series(y))
    counts = table.to_numpy(dtype=np.float64)
    return np.asarray(table.index, dtype=np.float64), (counts + smooth) / (counts.sum(axis=0) + 2 * smooth)


def evidence_of(codes: FloatArray, y: FloatArray, smooth: float) -> dict[float, float]:
    """The weight of evidence of each category: the log of its share of the ones over its share of the zeros."""
    categories, shares = shares_of(codes, y, smooth)
    return {float(k): float(np.log(row[1] / row[0])) for k, row in zip(categories, shares, strict=True)}


def lookup(values: dict[float, float], codes: FloatArray, fallback: float) -> FloatArray:
    """The value of each code, the fallback for one without."""
    return np.array([values.get(float(c), fallback) for c in codes])


def cases() -> list[Case]:
    g = rng(517)
    n = 60
    x = np.column_stack(
        [g.choice(6, size=n, p=[0.3, 0.25, 0.2, 0.15, 0.08, 0.02]), g.choice(3, size=n)],
    ).astype(np.float64)
    # A category of one row, for the leave-one-out fallback.
    x[7, 0] = 9.0
    y = g.gamma(2.0, 1.0, size=n) + x[:, 1]
    labels = (g.uniform(size=n) < 0.25 + 0.2 * x[:, 1]).astype(np.float64)
    queries = np.array([[0.0, 0.0], [3.0, 2.0], [9.0, 1.0], [11.0, 0.0]])
    out: list[Case] = []
    for smooth in [0.0, 2.5]:
        total = y.sum()
        rest = (total - y) / (n - 1)
        train = np.empty_like(x)
        answers = np.empty_like(queries)
        for j in range(x.shape[1]):
            groups = pd.Series(y).groupby(pd.Series(x[:, j]))
            sums = groups.transform("sum").to_numpy(dtype=np.float64)
            others = groups.transform("count").to_numpy(dtype=np.float64) - 1 + smooth
            train[:, j] = np.where(others == 0, rest, (sums - y + smooth * rest) / np.where(others == 0, 1, others))
            means = {
                float(c): float((y[x[:, j] == c].sum() + smooth * y.mean()) / (np.sum(x[:, j] == c) + smooth))
                for c in np.unique(x[:, j])
            }
            answers[:, j] = lookup(means, queries[:, j], float(y.mean()))
        out.append(
            case(
                f"leave_one_out/smooth_{smooth}",
                "leave_one_out",
                [x, y, queries],
                {"train": train, "transform": answers},
                smooth=smooth,
            )
        )
    for name, level, smooth in [("median", 0.5, 1.0), ("tail", 0.9, 0.0), ("low", 0.2, 5.0)]:
        train = np.empty_like(x)
        answers = np.empty_like(queries)
        for j in range(x.shape[1]):
            values, overall = quantile_of(x[:, j], y, level, smooth)
            answers[:, j] = lookup(values, queries[:, j], overall)
            for inside, held in KFold(FOLDS).split(x):
                values, overall = quantile_of(x[inside, j], y[inside], level, smooth)
                train[held, j] = lookup(values, x[held, j], overall)
        out.append(
            case(
                f"quantile/{name}",
                "quantile",
                [x, y, queries],
                {"train": train, "transform": answers},
                quantile=level,
                smooth=smooth,
                folds=FOLDS,
            )
        )
    for smooth in [1.0, 0.5]:
        train = np.empty_like(x)
        answers = np.empty_like(queries)
        value = np.empty(x.shape[1])
        for j in range(x.shape[1]):
            values = evidence_of(x[:, j], labels, smooth)
            answers[:, j] = lookup(values, queries[:, j], 0.0)
            _, shares = shares_of(x[:, j], labels, smooth)
            value[j] = float(((shares[:, 1] - shares[:, 0]) * np.log(shares[:, 1] / shares[:, 0])).sum())
            for inside, held in StratifiedKFold(FOLDS).split(x, labels):
                train[held, j] = lookup(evidence_of(x[inside, j], labels[inside], smooth), x[held, j], 0.0)
        out.append(
            case(
                f"evidence/smooth_{smooth}",
                "evidence",
                [x, labels, queries],
                {"train": train, "transform": answers, "value": value},
                smooth=smooth,
                folds=FOLDS,
            )
        )
    # With nothing added, a category's evidence is its log odds less the overall log odds: the coefficients of a
    # logistic regression on the category indicators. Every category needs both classes.
    z = x[:, [1]]
    design = pd.get_dummies(pd.Series(z[:, 0])).to_numpy(dtype=np.float64)
    fitted = sm.Logit(labels, design).fit(disp=False, method="newton", tol=1e-12, maxiter=100)
    log_odds = np.asarray(fitted.params, dtype=np.float64)
    prior = float(np.log(labels.sum() / (n - labels.sum())))
    out.append(
        case(
            "evidence/logistic",
            "evidence_logistic",
            [z, labels, np.array([[0.0], [1.0], [2.0]])],
            {"transform": (log_odds - prior)[:, None]},
            rtol=1e-9,
            atol=1e-10,
        )
    )
    return out
