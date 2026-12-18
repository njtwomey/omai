"""The random survival forest against exhaustive log-rank trees written out with statsmodels and numpy.

No installed library grows a random survival forest (scikit-survival and randomForestSRC are not installed). The forest
is random through its bootstrap samples and through the thresholds it tries, so the cases fix both: the bootstrap counts
are inputs (the counts the engine draws for its key 0, which the test checks it still draws), every feature is tried
(`mtry = p`) and every distinct value is a threshold (`nsplit = 0`). What remains is deterministic and is written out
here from the definitions: a node of fewer than `2 minLeaf` subjects, without an event or at the depth limit is a leaf;
otherwise the split is the threshold of a feature with the largest absolute standardised log-rank statistic (the square
root of the chi-squared of statsmodels' `survdiff`), among the splits that leave `minLeaf` subjects on each side, or the
log-rank score statistic of Hothorn and Lausen (the scores `delta_i - H(t_i)`, the permutation mean and variance of
their sum on one side); a leaf holds the Nelson-Aalen cumulative hazard of its in-bag subjects, repeats counted. The
forest averages the leaves' cumulative hazards, its mortality sums the hazard over the event times of the sample, and
the out-of-bag mortality of a subject averages the mortality of the leaves in the trees that did not draw it. The
concordance is Harrell's, from its definition."""

import numpy as np
import scipy
import statsmodels
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from statsmodels.duration.survfunc import survdiff

REFERENCE: dict[str, str] = {
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "statsmodels": statsmodels.__version__,
}

# The in-bag counts of six trees on 40 subjects that the engine draws for `key(0)`.
BOOTSTRAP_ROWS: tuple[str, ...] = (
    "1 1 2 0 2 0 1 1 0 0 4 0 0 0 0 2 0 1 4 0 2 3 1 0 0 1 2 1 2 1 0 2 1 1 0 0 1 0 1 2",
    "0 1 0 1 1 0 1 0 2 0 0 1 2 1 1 2 2 2 1 0 1 1 1 0 1 1 1 1 1 0 1 0 2 3 2 0 1 1 3 1",
    "0 2 0 2 4 1 0 0 1 1 2 0 1 0 1 1 4 2 1 0 1 2 2 0 0 0 2 1 0 2 0 2 0 1 1 0 0 0 1 2",
    "3 0 1 2 2 2 1 0 1 1 1 0 1 3 1 1 2 0 1 1 0 1 0 1 2 0 0 1 1 0 2 2 1 0 1 2 1 0 1 0",
    "2 0 1 0 0 1 2 2 2 1 1 4 2 0 0 1 1 3 2 0 0 1 1 0 0 1 1 0 1 1 2 0 1 0 0 1 1 1 1 2",
    "0 0 2 2 2 3 2 2 0 1 1 0 0 1 0 0 0 1 1 2 0 1 0 1 1 2 2 0 2 1 0 2 1 0 0 1 2 3 1 0",
)
BOOTSTRAP_COUNTS: list[list[int]] = [[int(v) for v in row.split()] for row in BOOTSTRAP_ROWS]

MARKER = -999.0
"""Stands for NaN (a subject that every tree drew has no out-of-bag mortality) and for leaf values at internal nodes."""


class Tree:
    """A survival tree in the parallel arrays of the engine, root first."""

    def __init__(self) -> None:
        self.feature: list[int] = []
        self.threshold: list[float] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.size: list[int] = []
        self.events: list[int] = []
        self.statistic: list[float] = []
        self.leaf_time: list[FloatArray] = []
        self.leaf_hazard: list[FloatArray] = []
        self.mortality: list[float] = []
        self.tied: list[bool] = []


def nelson_aalen(time: FloatArray, event: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The distinct event times of a sample and the cumulative hazard `sum d / n` from each on."""
    times = np.unique(time[event == 1])
    hazard = np.cumsum([np.sum((time == t) & (event == 1)) / np.sum(time >= t) for t in times])
    return times, np.asarray(hazard, dtype=np.float64)


def step_at(times: FloatArray, values: FloatArray, t: float) -> float:
    """The value of a right-continuous step function at t, zero before its first time."""
    k = int(np.searchsorted(times, t, side="right"))
    return 0.0 if k == 0 else float(values[k - 1])


def logrank(time: FloatArray, event: FloatArray, left: FloatArray) -> float:
    """The absolute standardised log-rank statistic of a split: the square root of statsmodels' chi-squared."""
    if np.sum(event) == 0:
        return 0.0
    try:
        chi2, _ = survdiff(time, event, left)
    except np.linalg.LinAlgError:
        # statsmodels cannot invert a variance of zero, where the statistic is taken to be zero.
        return 0.0
    return float(np.sqrt(chi2)) if np.isfinite(chi2) else 0.0


def logrank_score(time: FloatArray, event: FloatArray, left: FloatArray) -> float:
    """The absolute standardised log-rank score statistic of Hothorn and Lausen of a split."""
    m = len(time)
    scores = np.array(
        [
            event[i]
            - sum(np.sum((time == t) & (event == 1)) / np.sum(time >= t) for t in np.unique(time) if t <= time[i])
            for i in range(m)
        ]
    )
    n_left = int(np.sum(left))
    variance = n_left * (m - n_left) * float(np.sum((scores - scores.mean()) ** 2)) / (m * (m - 1))
    if variance <= 0:
        return 0.0
    return float(abs(np.sum(scores[left == 1]) - n_left * scores.mean()) / np.sqrt(variance))


def grow(
    x: FloatArray,
    time: FloatArray,
    event: FloatArray,
    rows: list[int],
    min_leaf: int,
    max_depth: int,
    rule: str,
    event_times: FloatArray,
) -> Tree:
    """One tree on the in-bag rows (repeats allowed) with every feature and every threshold tried."""
    tree = Tree()
    statistic_of = logrank if rule == "logrank" else logrank_score

    def build(here: list[int], depth: int) -> int:
        idx = np.array(here)
        t, d = time[idx], event[idx]
        m = len(here)
        times, hazard = nelson_aalen(t, d)
        node = len(tree.feature)
        tree.feature.append(-1)
        tree.threshold.append(0.0)
        tree.left.append(-1)
        tree.right.append(-1)
        tree.size.append(m)
        tree.events.append(int(np.sum(d)))
        tree.statistic.append(0.0)
        tree.leaf_time.append(times)
        tree.leaf_hazard.append(hazard)
        tree.mortality.append(sum(step_at(times, hazard, float(e)) for e in event_times))
        tree.tied.append(False)
        if m < 2 * min_leaf or np.sum(d) == 0 or depth >= max_depth:
            return node
        # The engine tries the values of a feature in the order of the subjects' times and keeps the first of the
        # splits that share the largest statistic (they differ only by subjects that have left the risk set), so the
        # same is done here; a tie between features would depend on an order drawn from a key, and is refused.
        best_per_feature: list[tuple[float, int, float]] = []
        left_sets: dict[int, frozenset[int]] = {}
        for f in range(x.shape[1]):
            by_time = np.argsort(t, kind="stable")
            values = x[idx, f][by_time]
            top = float(np.max(values))
            cuts = [float(v) for v in dict.fromkeys(values.tolist()) if v < top]
            best = (0.0, f, 0.0)
            runner_up = 0.0
            for cut in cuts:
                left = (x[idx, f] <= cut).astype(np.float64)
                n_left = int(np.sum(left))
                if n_left < min_leaf or m - n_left < min_leaf:
                    continue
                s = statistic_of(t, d, left)
                if s > best[0] + 1e-12:
                    runner_up = max(runner_up, best[0])
                    best = (s, f, cut)
                elif s < best[0] - 1e-12:
                    runner_up = max(runner_up, s)
                else:
                    pass
            assert best[0] - runner_up > 1e-9 or best[0] == 0.0, f"near tie within a feature {best} {runner_up}"
            best_per_feature.append(best)
            left_sets[f] = frozenset(i for i in here if x[i, f] <= best[2])
        best_per_feature.sort(key=lambda s: -s[0])
        best_stat, best_f, best_cut = best_per_feature[0]
        # Only a statistic above zero makes a split.
        if best_stat <= 0:
            return node
        # Features that tie must cut the node in the same two sets: the children are then the same whichever the engine
        # picks, and only the feature and threshold of the node are left open (the `tied` array marks the node).
        tied = [s for s in best_per_feature if best_stat - s[0] < 1e-9]
        assert all(abs(best_stat - s[0]) < 1e-12 for s in tied), f"near tie between features {best_per_feature}"
        assert len({left_sets[s[1]] for s in tied}) == 1, f"features tie with different cuts {tied}"
        tree.tied[node] = len(tied) > 1
        goes_left = [i for i in here if x[i, best_f] <= best_cut]
        goes_right = [i for i in here if x[i, best_f] > best_cut]
        left_id = build(goes_left, depth + 1)
        right_id = build(goes_right, depth + 1)
        tree.feature[node] = best_f
        tree.threshold[node] = best_cut
        tree.left[node] = left_id
        tree.right[node] = right_id
        tree.statistic[node] = best_stat
        return node

    build(rows, 0)
    return tree


def leaf_of(tree: Tree, row: FloatArray) -> int:
    node = 0
    while tree.feature[node] >= 0:
        node = tree.left[node] if row[tree.feature[node]] <= tree.threshold[node] else tree.right[node]
    return node


def harrell(time: FloatArray, event: FloatArray, risk: FloatArray) -> float:
    """Harrell's concordance of a risk score: ties in the score count one half."""
    concordant = comparable = 0.0
    for i in range(len(time)):
        if event[i] != 1:
            continue
        for j in range(len(time)):
            if i != j and (time[i] < time[j] or (time[i] == time[j] and event[j] == 0)):
                comparable += 1
                concordant += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return concordant / comparable


def forest_case(
    name: str,
    x: FloatArray,
    time: FloatArray,
    event: FloatArray,
    xq: FloatArray,
    min_leaf: int,
    max_depth: int,
    rule: str,
) -> Case:
    counts = np.array(BOOTSTRAP_COUNTS, dtype=np.float64)
    event_times = np.unique(time[event == 1])
    trees: list[Tree] = []
    for row in counts:
        rows = [i for i in range(len(time)) for _ in range(int(row[i]))]
        trees.append(grow(x, time, event, rows, min_leaf, max_depth, rule, event_times))
    out: dict[str, FloatArray] = {}
    for b, tree in enumerate(trees):
        internal = np.array(tree.feature) >= 0
        tied = np.array(tree.tied)
        out[f"tied{b}"] = tied.astype(np.float64)
        out[f"feature{b}"] = np.where(tied, 0.0, np.array(tree.feature, dtype=np.float64))
        out[f"threshold{b}"] = np.where(tied, 0.0, np.array(tree.threshold))
        out[f"left{b}"] = np.array(tree.left, dtype=np.float64)
        out[f"right{b}"] = np.array(tree.right, dtype=np.float64)
        out[f"size{b}"] = np.array(tree.size, dtype=np.float64)
        out[f"events{b}"] = np.array(tree.events, dtype=np.float64)
        out[f"statistic{b}"] = np.array(tree.statistic)
        out[f"mortality{b}"] = np.array(tree.mortality)
        end = [h[-1] if len(h) else 0.0 for h in tree.leaf_hazard]
        out[f"leafHazard{b}"] = np.where(internal, MARKER, np.array(end))
    grid = np.linspace(0.0, 1.2 * float(np.max(time)), 9)

    def hazard_at(rows: FloatArray, times: FloatArray) -> FloatArray:
        return np.array(
            [
                [
                    np.mean(
                        [step_at(t.leaf_time[k], t.leaf_hazard[k], float(s)) for t in trees for k in [leaf_of(t, row)]]
                    )
                    for s in times
                ]
                for row in rows
            ]
        )

    hazard = hazard_at(xq, event_times)
    out["hazard"] = hazard
    out["survival"] = np.exp(-hazard)
    out["hazardGrid"] = hazard_at(xq, grid)
    out["mortality"] = np.array([np.mean([t.mortality[leaf_of(t, row)] for t in trees]) for row in xq])
    oob = np.full(len(time), np.nan)
    for i in range(len(time)):
        drawn = [t.mortality[leaf_of(t, x[i])] for t, row in zip(trees, counts, strict=True) if row[i] == 0]
        if drawn:
            oob[i] = np.mean(drawn)
    finite = np.isfinite(oob)
    out["oobMortality"] = np.where(finite, oob, MARKER)
    out["oobConcordance"] = np.array(harrell(time[finite], event[finite], oob[finite]))
    out["grid"] = grid
    return case(
        name,
        "forest",
        [x, time, event, counts, xq],
        out,
        rtol=1e-8,
        atol=1e-9,
        trees=len(trees),
        minLeaf=min_leaf,
        maxDepth=max_depth,
        splitRule=rule,
    )


SEED = 62
"""A seed for which no node of any tree has two splits of the same statistic (checked in `grow`)."""


def sample(seed: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Covariates, times and events of 40 subjects, and six query rows."""
    n = len(BOOTSTRAP_COUNTS[0])
    g = rng(seed)
    x = g.uniform(-1.0, 1.0, size=(n, 2))
    latent = g.weibull(1.5, size=n) * np.exp(-1.2 * x[:, 0] + 0.4 * x[:, 1]) * 5.0
    censor = g.exponential(9.0, size=n)
    time = np.minimum(latent, censor)
    event = (latent <= censor).astype(np.float64)
    xq = g.uniform(-1.0, 1.0, size=(6, 2))
    return x, time, event, xq


def cases() -> list[Case]:
    x, time, event, xq = sample(SEED)
    big = 10**6
    return [
        forest_case("logrank/minLeaf8", x, time, event, xq, 8, big, "logrank"),
        forest_case("logrank/minLeaf5", x, time, event, xq, 5, big, "logrank"),
        forest_case("logrank/minLeaf5/depth2", x, time, event, xq, 5, 2, "logrank"),
        forest_case("score/minLeaf8", x, time, event, xq, 8, big, "logrank-score"),
    ]
