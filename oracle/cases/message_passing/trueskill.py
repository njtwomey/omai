"""TrueSkill through time against the TrueSkill Through Time package of Landfried and Mocskos (`trueskillthroughtime`):
the learning curves of a history of matches after the package's forward and backward passes have converged (epsilon
1e-9), for the cycle of wins of its documentation (no drift), a history with drift, teams, draws and a three-team match,
and a newcomer rated against opponents with known skills (per-player priors). One game alone is the TrueSkill update
the package computes in closed form. The package's own normal distribution function is an approximation (relative error
about 1e-7, and its fixed points agree with the engine to about 5e-7), so the tolerance is 2e-6."""

from typing import TypedDict

import numpy as np
import trueskillthroughtime as ttt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"trueskillthroughtime": "1.1.0", "numpy": np.__version__}


class Match(TypedDict):
    teams: list[list[int]]
    scores: list[int]
    time: float


def curves(h: ttt.History) -> list[list[float]]:
    """Rows [player, time, mean, sd] of the learning curves, by time and then player."""
    rows: list[list[float]] = []
    for name, points in h.learning_curves().items():
        for time, g in points:
            rows.append([float(name), float(time), float(g.mu), float(g.sigma)])
    return sorted(rows, key=lambda r: (r[1], r[0]))


def history(
    matches: list[Match], gamma: float, p_draw: float, priors: dict[str, ttt.Player] | None = None
) -> ttt.History:
    composition = [[[str(p) for p in team] for team in m["teams"]] for m in matches]
    results = [[float(s) for s in m["scores"]] for m in matches]
    times = [m["time"] for m in matches]
    h = ttt.History(composition, results, times, priors or {}, gamma=gamma, p_draw=p_draw)
    h.convergence(epsilon=1e-9, iterations=500, verbose=False)
    return h


def cycle() -> Case:
    matches: list[Match] = [
        {"teams": [[0], [1]], "scores": [1, 0], "time": 1},
        {"teams": [[1], [2]], "scores": [1, 0], "time": 2},
        {"teams": [[2], [0]], "scores": [1, 0], "time": 3},
    ]
    h = history(matches, 0.0, 0.0)
    return case("cycle", "history", [matches], curves(h), rtol=2e-6, atol=2e-6, gamma=0.0, drawProbability=0.0)


def mixed() -> Case:
    g = rng(21)
    matches: list[Match] = []
    for i in range(14):
        time = float(i // 3)
        if i == 7:
            matches.append({"teams": [[0], [3], [1]], "scores": [2, 1, 0], "time": time})
            continue
        a, b, c = (int(v) for v in g.choice(4, size=3, replace=False))
        teams = [[a, c], [b]] if i % 4 == 1 else [[a], [b]]
        r = float(g.uniform())
        scores = [1, 1] if r < 0.2 else ([1, 0] if r < 0.7 else [0, 1])
        matches.append({"teams": teams, "scores": scores, "time": time})
    h = history(matches, 0.3, 0.2)
    return case("mixed", "history", [matches], curves(h), rtol=2e-6, atol=2e-6, gamma=0.3, drawProbability=0.2)


def newcomer() -> Case:
    g = rng(22)
    n = 16
    target = 2.0 / (1 + np.exp(-0.5 * (np.arange(n) - n / 2)))
    opponents = target + g.normal(0, 0.5, size=n)
    matches: list[Match] = []
    for i in range(n):
        won = g.normal(target[i]) > g.normal(opponents[i])
        matches.append({"teams": [[0], [i + 1]], "scores": [1, 0] if won else [0, 1], "time": float(i)})
    priors = {str(i + 1): ttt.Player(ttt.Gaussian(float(opponents[i]), 0.2)) for i in range(n)}
    h = history(matches, 0.15, 0.0, priors)
    prior = [[0.0, 6.0]] + [[float(m), 0.2] for m in opponents]
    return case(
        "newcomer",
        "history",
        [matches],
        curves(h),
        rtol=1e-5,
        atol=1e-5,
        gamma=0.15,
        drawProbability=0.0,
        prior=prior,
    )


def two_against_two() -> Case:
    # The package's documentation: four new players, the first team wins; each winner becomes N(2.361, 5.516).
    a = [ttt.Player() for _ in range(4)]
    game = ttt.Game([[a[0], a[1]], [a[2], a[3]]])
    post = game.posteriors()
    rows = [[float(i), 0.0, float(p.mu), float(p.sigma)] for i, p in enumerate([*post[0], *post[1]])]
    matches: list[Match] = [{"teams": [[0, 1], [2, 3]], "scores": [1, 0], "time": 0}]
    return case("two-against-two", "history", [matches], rows, rtol=2e-6, atol=2e-6, gamma=0.03, drawProbability=0.0)


def cases() -> list[Case]:
    return [cycle(), mixed(), newcomer(), two_against_two()]
