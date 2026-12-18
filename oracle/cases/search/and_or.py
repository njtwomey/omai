"""AND-OR search against aima-python (the port of `and_or_graph_search` in omai_oracle.aima_search) on random
nondeterministic problems: whether a plan without loops exists and, when it does, the plan itself, since both try the
actions and their results in the same order."""

import numpy as np
from omai_oracle.aima_search import NondeterministicProblem, and_or_graph_search
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"aima-python": "port of search.py (2024)"}


def random_problem(rng: np.random.Generator) -> tuple[list[list[tuple[str, list[int]]]], list[int]]:
    """A random table of actions and their results over a few states, and one or two goal states."""
    n = int(rng.integers(4, 9))
    table: list[list[tuple[str, list[int]]]] = []
    for _ in range(n):
        actions: list[tuple[str, list[int]]] = []
        for a in range(int(rng.integers(1, 4))):
            results = rng.choice(n, size=int(rng.integers(1, 4)), replace=False)
            actions.append((f"a{a}", [int(s) for s in results]))
        table.append(actions)
    goals = [int(s) for s in rng.choice(n, size=int(rng.integers(1, 3)), replace=False)]
    return table, goals


def cases() -> list[Case]:
    rng = np.random.default_rng(0)
    out: list[Case] = []
    for i in range(60):
        table, goals = random_problem(rng)
        initial = next(s for s in range(len(table)) if s not in goals)
        plan = and_or_graph_search(NondeterministicProblem(initial, goals, table))
        out.append(
            case(
                f"random/{i}",
                "andOrSearch",
                [],
                np.array(0.0),
                initial=initial,
                goals=goals,
                transitions=[[[a, results] for a, results in actions] for actions in table],
                plan=plan,
            )
        )
    return out
