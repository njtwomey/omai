"""Policy trees and the held-out checks of effect estimates: the exact tree of depth two against a search over every
pair of splits, the calibration test against statsmodels OLS with HC1 errors, and the group effects, the targeting curve
and the value of a rule written from their definitions.
"""

import numpy as np
import scipy
import statsmodels
import statsmodels.api as sm
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "statsmodels": statsmodels.__version__,
}

F64 = NDArray[np.float64]


def _best_leaf(scores: F64, rows: NDArray[np.bool_]) -> float:
    return float(np.max(scores[rows].sum(axis=0))) if rows.any() else -np.inf


def _best(x: F64, scores: F64, rows: NDArray[np.bool_], depth: int) -> float:
    """The largest total score of a tree of the depth over the rows, by trying every split."""
    best = _best_leaf(scores, rows)
    if depth == 0:
        return best
    for g in range(x.shape[1]):
        values = np.unique(x[rows, g])
        for threshold in (values[:-1] + values[1:]) / 2:
            left = rows & (x[:, g] <= threshold)
            right = rows & ~left
            best = max(best, _best(x, scores, left, depth - 1) + _best(x, scores, right, depth - 1))
    return best


def _groups(tau: F64, effects: F64, count: int) -> list[float]:
    n = len(tau)
    order = np.argsort(tau, kind="stable")
    out: list[float] = []
    off = spread = 0.0
    average = float(effects.mean())
    for g in range(count):
        rows = order[n * g // count : n * (g + 1) // count]
        predicted, found = float(tau[rows].mean()), float(effects[rows].mean())
        error = float(effects[rows].std(ddof=1) / np.sqrt(len(rows)))
        out += [predicted, found, error]
        off += len(rows) / n * abs(found - predicted)
        spread += len(rows) / n * abs(found - average)
    return [*out, 1 - off / spread]


def _toc(tau: F64, effects: F64) -> list[float]:
    """The mean effect of the top k less the average, with tied estimates sharing their mean score."""
    n = len(tau)
    shared = np.asarray([effects[tau == t].mean() for t in tau])
    order = np.argsort(-tau, kind="stable")
    toc = np.asarray([shared[order[: k + 1]].mean() - effects.mean() for k in range(n)])
    share = np.arange(1, n + 1) / n
    return [*toc.tolist(), float(toc.mean()), float((share * toc).mean())]


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, n, p, actions, round_to in [
        ("binary", 1, 18, 2, 2, 0.01),
        ("ties", 2, 24, 3, 2, 1.0),
        ("three", 3, 16, 2, 3, 0.01),
    ]:
        rng = np.random.default_rng(seed)
        x = np.round(rng.normal(size=(n, p)) / round_to) * round_to
        scores = rng.normal(size=(n, actions))
        rows = np.ones(n, dtype=bool)
        for depth in [1, 2]:
            out.append(
                case(
                    f"policy-tree/{name}/depth{depth}",
                    "policyTree",
                    [x, scores],
                    np.asarray([_best(x, scores, rows, depth) / n]),
                    rtol=1e-10,
                    atol=1e-12,
                    depth=depth,
                )
            )
    rng = np.random.default_rng(7)
    n = 200
    tau = np.round(rng.normal(size=n), 1)
    effects = 0.3 + 0.8 * tau + rng.normal(size=n) * (1 + np.abs(tau))
    fit = sm.OLS(effects, sm.add_constant(tau)).fit(cov_type="HC1")
    slope_calibrated = fit.t_test("x1 = 1")
    out.append(
        case(
            "calibration-test",
            "calibrationTest",
            [tau, effects],
            np.asarray(
                [*fit.params, *fit.bse, fit.pvalues[1], float(np.asarray(slope_calibrated.pvalue))], dtype=np.float64
            ),
            rtol=1e-8,
            atol=1e-12,
        )
    )
    out.append(
        case(
            "grouped-effects",
            "groupedEffects",
            [tau, effects],
            np.asarray(_groups(tau, effects, 5)),
            rtol=1e-10,
            atol=1e-12,
        )
    )
    out.append(
        case(
            "targeting-curve", "targetingCurve", [tau, effects], np.asarray(_toc(tau, effects)), rtol=1e-10, atol=1e-12
        )
    )
    scores = rng.normal(size=(n, 3))
    actions = rng.integers(0, 3, size=n)
    own = scores[np.arange(n), actions]
    best = int(np.argmax(scores.mean(axis=0)))
    gain = own - scores[:, best]
    values = [own, *[scores[:, a] for a in range(3)], gain]
    out.append(
        case(
            "evaluate-policy",
            "evaluatePolicy",
            [actions.astype(np.float64), scores],
            np.asarray([v for c in values for v in (c.mean(), c.std(ddof=1) / np.sqrt(n))]),
            rtol=1e-10,
            atol=1e-12,
        )
    )
    return out
