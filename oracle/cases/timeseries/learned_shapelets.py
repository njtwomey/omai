"""Learned shapelets (timeseries/learned-shapelets.ts) against the model of Grabocka et al. (2014) written out in torch.

tslearn's `LearningShapelets` needs keras and is not installed, so the reference is the model written from the paper:
the distance of a series to a shapelet is the soft minimum of the windows' mean squared differences, sum_j D_j
exp(alpha D_j) / sum_j exp(alpha D_j), a softmax classifier acts on those distances, and the loss is the mean
cross-entropy plus ridge / 2 times the squared classifier weights (the biases are free). torch computes the value and,
by autograd, the exact gradient at given parameters, so the library's hand-written gradient is held to an independent
one. The fits are fixed-length full-batch runs of torch's optimisers (SGD, SGD with momentum, Adam) from the same
shapelets, compared with the library's gradient solver on its whole set. The parameters are packed as the library packs
them: the shapelets row by row, then for each class its bias followed by its weight on each shapelet."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"torch": torch.__version__, "numpy": np.__version__}

type Vector = npt.NDArray[np.float64]
type Matrix = npt.NDArray[np.float64]

K, L, C = 2, 5, 2
ALPHA, RIDGE = -5.0, 0.01


def logits_of(series: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """The class scores of every series: the biases plus the weights on the soft-minimum distances."""
    shapelets = theta[: K * L].reshape(K, L)
    weights = theta[K * L :].reshape(C, K + 1)
    windows = series.unfold(1, L, 1)  # [n, windows, L]
    distance = ((windows[:, :, None, :] - shapelets[None, None, :, :]) ** 2).mean(dim=3)  # [n, windows, K]
    softmin = (distance * torch.softmax(ALPHA * distance, dim=1)).sum(dim=1)  # [n, K]
    return weights[:, 0][None, :] + softmin @ weights[:, 1:].T


def objective_of(series: torch.Tensor, labels: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """The mean cross-entropy plus the ridge penalty on the classifier weights."""
    loss = torch.nn.functional.cross_entropy(logits_of(series, theta), labels)
    weights = theta[K * L :].reshape(C, K + 1)[:, 1:]
    return loss + 0.5 * RIDGE * (weights**2).sum()


def value_and_gradient(series: Matrix, labels: Vector, theta: Vector) -> tuple[float, Vector]:
    t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    value = objective_of(torch.tensor(series), torch.tensor(labels, dtype=torch.long), t)
    value.backward()
    assert t.grad is not None
    return float(value.item()), t.grad.numpy().astype(np.float64)


def sgd(theta: torch.Tensor) -> torch.optim.Optimizer:
    return torch.optim.SGD([theta], lr=0.1)


def sgd_momentum(theta: torch.Tensor) -> torch.optim.Optimizer:
    return torch.optim.SGD([theta], lr=0.05, momentum=0.9)


def adam(theta: torch.Tensor) -> torch.optim.Optimizer:
    return torch.optim.Adam([theta], lr=0.05)


def dataset(g: np.random.Generator) -> tuple[Matrix, Vector]:
    """Twenty series of length 20: class 1 carries a bump somewhere, class 0 is noise."""
    n, t = 20, 20
    series = 0.15 * g.normal(size=(n, t))
    labels = np.tile(np.array([0.0, 1.0]), n // 2)
    bump = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    for i in range(n):
        if labels[i] == 1.0:
            at = int(g.integers(0, t - 5))
            series[i, at : at + 5] += bump
    return series, labels


def cases() -> list[Case]:
    g = rng(2014)
    series, labels = dataset(g)
    out: list[Case] = []
    knobs = {"nShapelets": K, "length": L, "alpha": ALPHA, "ridge": RIDGE, "classes": C}
    for i in range(3):
        theta = 0.6 * g.normal(size=K * L + C * (K + 1))
        value, gradient = value_and_gradient(series, labels, theta)
        with torch.no_grad():
            probabilities = torch.softmax(logits_of(torch.tensor(series), torch.tensor(theta)), dim=1).numpy()
        out.append(
            case(
                f"objective/{i}",
                "objective",
                [series, labels, theta],
                {"value": np.asarray(value), "gradient": gradient, "probabilities": probabilities},
                rtol=1e-9,
                atol=1e-11,
                **knobs,
            )
        )
    # The fit: full-batch gradient steps from the same shapelets (a window of each class) with zero classifier weights.
    # The soft-minimum model has no finite minimiser in general (a shapelet moved far away separates the classes at no
    # cost), so the fits are fixed-length runs of torch's own optimisers, which are deterministic and the same recursion
    # as the library's.
    start_shapelets = np.stack([series[1, 4:9], series[0, 3:8]])
    theta0 = np.concatenate([start_shapelets.ravel(), np.zeros(C * (K + 1))])
    x_all, y_all = torch.tensor(series), torch.tensor(labels, dtype=torch.long)
    steps = 100
    runs: list[tuple[str, str, dict[str, float], Callable[[torch.Tensor], torch.optim.Optimizer]]] = [
        ("sgd", "sgd", {"learningRate": 0.1}, sgd),
        ("sgd-momentum", "sgd", {"learningRate": 0.05, "momentum": 0.9}, sgd_momentum),
        ("adam", "adam", {"learningRate": 0.05}, adam),
    ]
    for name, family, library, make in runs:
        theta = torch.tensor(theta0, requires_grad=True)
        optimiser = make(theta)
        for _ in range(steps):
            optimiser.zero_grad()
            objective_of(x_all, y_all, theta).backward()
            optimiser.step()
        with torch.no_grad():
            final = float(objective_of(x_all, y_all, theta).item())
            accuracy = float((logits_of(x_all, theta).argmax(dim=1).numpy() == labels).mean())
        out.append(
            case(
                f"fit/{name}",
                "fit",
                [series, labels, start_shapelets],
                {
                    "parameters": theta.detach().numpy().astype(np.float64),
                    "objective": np.asarray(final),
                    "accuracy": np.asarray(accuracy),
                },
                rtol=1e-8,
                atol=1e-10,
                optimiser=family,
                steps=steps,
                **library,
                **knobs,
            )
        )
    return out
