"""The multivariate and matrix t, the multivariate hypergeometric, the normal-inverse-gamma and random tables against
scipy.stats."""

from typing import Any

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy import stats

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}

# scipy-stubs types the degrees of freedom as an integer; scipy takes any positive number.
stats_any: Any = stats


def spd(g: np.random.Generator, d: int) -> FloatArray:
    a = g.normal(size=(d, d))
    return np.asarray(a @ a.T + d * np.eye(d), dtype=np.float64)


def t_cases() -> list[Case]:
    g = rng(51)
    out: list[Case] = []
    for i, (d, df) in enumerate([(2, 1.5), (3, 4.0), (4, 30.0)]):
        loc, shape = g.normal(size=d), spd(g, d)
        x = g.normal(size=(5, d)) * 2
        nu = np.array(df)
        frozen: Any = stats_any.multivariate_t(loc, shape, df)
        out.append(case(f"multivariateT/{i}/logProb", "tLogProb", [nu, loc, shape, x], frozen.logpdf(x), rtol=1e-10))
        out.append(
            case(
                f"multivariateT/{i}/entropy",
                "tEntropy",
                [nu, loc, shape],
                np.array(stats_any.multivariate_t.entropy(loc, shape, df)),
                rtol=1e-10,
            )
        )
    for i, (m, n, df) in enumerate([(2, 3, 2.5), (3, 2, 6.0)]):
        mean, row, column = g.normal(size=(m, n)), spd(g, m), spd(g, n)
        points = g.normal(size=(4, m, n))
        values = np.array([stats_any.matrix_t.logpdf(p, mean, row, column, df) for p in points])
        out.append(
            case(f"matrixT/{i}/logProb", "matrixTLogProb", [np.array(df), mean, row, column, points], values, rtol=1e-9)
        )
    return out


def joint_cases() -> list[Case]:
    g = rng(52)
    counts = np.array([10.0, 20.0, 5.0])
    draws = np.array(12.0)
    urn = stats.multivariate_hypergeom(counts.astype(int), 12)
    x = np.array([[4, 6, 2], [0, 10, 2], [10, 0, 2], [3, 9, 0], [5, 5, 5]], dtype=np.float64)
    out = [
        case("urn/logProb", "urnLogProb", [counts, draws, x], urn.logpmf(x.astype(int)), rtol=1e-10),
        case("urn/mean", "urnMean", [counts, draws], urn.mean(), rtol=1e-12),
        case("urn/variance", "urnVariance", [counts, draws], urn.var(), rtol=1e-12),
    ]
    points = np.column_stack([g.normal(size=6), np.exp(g.normal(size=6))])
    for i, (mu, lam, a, b) in enumerate([(1.0, 2.0, 3.0, 4.0), (-0.5, 0.3, 2.5, 0.7)]):
        params = [np.array(v) for v in (mu, lam, a, b)]
        law = stats_any.normal_inverse_gamma(mu, lam, a, b)
        mean, variance = np.array(law.mean()), np.array(law.var())
        values = law.logpdf(points[:, 0], points[:, 1])
        out.append(case(f"nig/{i}/logProb", "nigLogProb", [*params, points], values, rtol=1e-10))
        out.append(case(f"nig/{i}/mean", "nigMean", params, mean, rtol=1e-12))
        out.append(case(f"nig/{i}/variance", "nigVariance", params, variance, rtol=1e-12))
    rows, columns = np.array([4.0, 6.0, 2.0]), np.array([5.0, 7.0])
    table = stats.random_table(rows.astype(int), columns.astype(int))
    tables = [np.array([[2, 2], [2, 4], [1, 1]]), np.array([[4, 0], [1, 5], [0, 2]])]
    values = np.array([table.logpmf(t) for t in tables])
    stacked = np.stack(tables).astype(np.float64)
    out.append(case("table/logProb", "tableLogProb", [rows, columns, stacked], values, rtol=1e-10))
    out.append(case("table/mean", "tableMean", [rows, columns], table.mean(), rtol=1e-12))
    return out


def cases() -> list[Case]:
    return t_cases() + joint_cases()
