"""Markov-switching models against statsmodels' MarkovRegression and MarkovAutoregression: the likelihood and the
filtered and smoothed regime probabilities at given parameters, and the likelihood reached by a fit (Hamilton's GNP
series among them)."""

import ast
import json
import warnings
from collections.abc import Mapping
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

REFERENCE: dict[str, str] = {"statsmodels": version("statsmodels"), "numpy": np.__version__}

type Vec = npt.NDArray[np.float64]


class Results(Protocol):
    """What is read of statsmodels' results."""

    llf: float
    filtered_marginal_probabilities: Vec
    smoothed_marginal_probabilities: Vec


def gnp() -> Vec:
    """Hamilton's quarterly GNP growth, 1951 to 1984, as statsmodels' tests hold it."""
    package = find_spec("statsmodels")
    assert package is not None and package.origin is not None
    source = Path(package.origin).parent / "tsa/regime_switching/tests/test_markov_autoregression.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "rgnp":
            return np.asarray(ast.literal_eval(node.value), dtype=np.float64)
    raise LookupError("rgnp is not in the statsmodels tests")


def switching(g: np.random.Generator, n: int, means: list[float], scales: list[float], phi: float) -> Vec:
    """A series whose mean and noise move with a sticky chain, with an autoregression about the mean."""
    k = len(means)
    state, about = 0, 0.0
    y = np.empty(n)
    for t in range(n):
        if g.random() < 0.08:
            state = int((state + 1 + g.integers(k - 1)) % k)
        about = phi * about + scales[state] * g.standard_normal()
        y[t] = means[state] + about
    return y


type Model = MarkovRegression | MarkovAutoregression


def named(model: Model, values: dict[str, float]) -> Vec:
    # MarkovRegression writes a coefficient that does not switch as x1[1].
    return np.asarray(
        [values[name] if name in values else values[name.split("[")[0]] for name in model.param_names],
        dtype=np.float64,
    )


def parameters(
    transition: list[list[float]], means: list[float], coefficients: list[list[float]], variances: list[float]
) -> str:
    return json.dumps({"transition": transition, "means": means, "coefficients": coefficients, "variances": variances})


def statsmodels_names(
    transition: list[list[float]],
    means: list[float],
    coefficients: list[list[float]],
    variances: list[float],
    switching_variance: bool,
    switching_ar: bool,
    mean_name: str,
    ar_name: str,
) -> dict[str, float]:
    """statsmodels writes p[i->j] for the move from i to j, all but the last j, and names per regime."""
    k, order = len(means), len(coefficients[0])
    out = {f"p[{i}->{j}]": transition[i][j] for i in range(k) for j in range(k - 1)}
    out |= {f"{mean_name}[{i}]": means[i] for i in range(k)}
    if switching_variance:
        out |= {f"sigma2[{i}]": variances[i] for i in range(k)}
    else:
        out["sigma2"] = variances[0]
    for lag in range(order):
        if switching_ar:
            out |= {f"{ar_name}{lag + 1}[{i}]": coefficients[i][lag] for i in range(k)}
        else:
            out[f"{ar_name}{lag + 1}"] = coefficients[0][lag]
    return out


def smoothed(result: Results) -> Vec:
    """The likelihood, then the filtered and the smoothed probabilities row by row."""
    filtered = np.asarray(result.filtered_marginal_probabilities, dtype=np.float64)
    smooth = np.asarray(result.smoothed_marginal_probabilities, dtype=np.float64)
    return np.concatenate([[float(result.llf)], filtered.ravel(), smooth.ravel()])


def cases() -> list[Case]:
    g = rng(211)
    y = gnp()
    two = switching(g, 90, [0.0, 3.0], [0.8, 1.6], 0.5)
    three = switching(g, 120, [-4.0, 0.0, 5.0], [1.0, 1.0, 1.5], 0.0)
    out: list[Case] = []

    def at(
        name: str,
        model: Model,
        series: Vec,
        spec: Mapping[str, bool | int | str],
        values: tuple[list[list[float]], list[float], list[list[float]], list[float]],
        mean_name: str,
        ar_name: str,
    ) -> None:
        transition, means, coefficients, variances = values
        names = statsmodels_names(
            transition,
            means,
            coefficients,
            variances,
            bool(spec.get("switchingVariance", False)),
            bool(spec.get("switchingCoefficients", False)),
            mean_name,
            ar_name,
        )
        result = cast("Results", model.smooth(named(model, names)))
        out.append(
            case(
                f"smooth/{name}",
                "smooth",
                [series],
                smoothed(result),
                rtol=1e-9,
                atol=1e-9,
                spec=json.dumps(spec),
                parameters=parameters(*values),
            )
        )

    hamilton = MarkovAutoregression(y, k_regimes=2, order=4, switching_ar=False)
    published: tuple[list[list[float]], list[float], list[list[float]], list[float]] = (
        [[0.754673, 0.245327], [0.095915, 0.904085]],
        [-0.358811, 1.163516],
        [[0.013486, -0.057521, -0.246983, -0.212923]] * 2,
        [0.59137, 0.59137],
    )
    at("hamilton", hamilton, y, {"order": 4}, published, "const", "ar.L")
    # Order 1: with a switching variance and a higher order, statsmodels 0.14 takes the variance of an earlier regime
    # (`_conditional_loglikelihoods` reshapes it to three axes whatever the order).
    ar_both = MarkovAutoregression(two, k_regimes=2, order=1, switching_ar=True, switching_variance=True)
    values = ([[0.9, 0.1], [0.2, 0.8]], [0.2, 2.8], [[0.5], [0.3]], [0.7, 2.4])
    spec = {"order": 1, "switchingCoefficients": True, "switchingVariance": True}
    at("all-switch", ar_both, two, spec, values, "const", "ar.L")
    ar_shared = MarkovAutoregression(two, k_regimes=2, order=2, switching_ar=True)
    values2 = ([[0.9, 0.1], [0.2, 0.8]], [0.2, 2.8], [[0.5, -0.1], [0.3, 0.1]], [0.7, 0.7])
    at("coefficients-switch", ar_shared, two, {"order": 2, "switchingCoefficients": True}, values2, "const", "ar.L")
    means_only = MarkovRegression(three, k_regimes=3, switching_variance=True)
    rows = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.02, 0.08, 0.9]]
    values3: tuple[list[list[float]], list[float], list[list[float]], list[float]] = (
        rows,
        [-3.5, 0.3, 4.8],
        [[], [], []],
        [1.2, 0.8, 2.5],
    )
    at("three-regimes", means_only, three, {"regimes": 3, "switchingVariance": True}, values3, "const", "x")
    lags = np.column_stack([two[1:-1], two[:-2]])
    regression = MarkovRegression(two[2:], k_regimes=2, exog=lags, switching_exog=False)
    shared = ([[0.9, 0.1], [0.2, 0.8]], [0.1, 1.4], [[0.4, 0.1]] * 2, [1.3, 1.3])
    at("intercept", regression, two, {"order": 2, "form": "intercept"}, shared, "const", "x")

    for name, model, series, spec in (
        ("hamilton", hamilton, y, {"order": 4}),
        ("all-switch", ar_both, two, {"order": 1, "switchingCoefficients": True, "switchingVariance": True}),
        ("three-regimes", means_only, three, {"regimes": 3, "switchingVariance": True}),
        ("intercept", regression, two, {"order": 2, "form": "intercept"}),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.random.seed(5)
            result = cast("Results", model.fit())
        out.append(
            case(f"fit/{name}", "fit", [series], np.asarray([float(result.llf)]), rtol=1e-6, spec=json.dumps(spec))
        )
    return out
