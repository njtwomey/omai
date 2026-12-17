"""Deep SVDD against the same training written in torch: a small network without bias terms, the centre from its first
outputs, and full-batch gradient descent on the one-class and soft-boundary objectives of Ruff et al. (2018). The
squared radius of the soft boundary is the (1 - nu) quantile of the squared distances at each step."""

from importlib.metadata import version

import numpy as np
import torch
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"torch": version("torch"), "numpy": np.__version__}

TOL = {"rtol": 1e-8, "atol": 1e-10}
EPS = 0.1
RATE = 0.5
DECAY = 0.1
STEPS = 6


def _network(x: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.leaky_relu(x @ first.T, 0.01) @ second.T


def _train(
    x: NDArray[np.float64], first: NDArray[np.float64], second: NDArray[np.float64], nu: float | None
) -> dict[str, NDArray[np.float64]]:
    rows = torch.tensor(x, dtype=torch.float64)
    w1 = torch.tensor(first, dtype=torch.float64, requires_grad=True)
    w2 = torch.tensor(second, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        centre = _network(rows, w1, w2).mean(0)
        centre[(centre.abs() < EPS) & (centre < 0)] = -EPS
        centre[(centre.abs() < EPS) & (centre >= 0)] = EPS
    optimiser = torch.optim.SGD([w1, w2], lr=RATE)
    losses: list[float] = []
    for _ in range(STEPS):
        optimiser.zero_grad()
        d2 = ((_network(rows, w1, w2) - centre) ** 2).sum(1)
        if nu is None:
            data = d2.mean()
        else:
            radius2 = torch.quantile(d2.detach(), 1 - nu)
            data = radius2 + torch.clamp(d2 - radius2, min=0).mean() / nu
        loss = data + DECAY / 2 * ((w1**2).sum() + (w2**2).sum())
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        optimiser.step()  # pyright: ignore[reportUnknownMemberType]
        losses.append(float(loss.detach()))
    with torch.no_grad():
        d2 = ((_network(rows, w1, w2) - centre) ** 2).sum(1)
    return {
        "centre": centre.numpy(),
        "losses": np.asarray(losses),
        "distances": d2.numpy(),
        "first": w1.detach().numpy(),
        "second": w2.detach().numpy(),
    }


def cases() -> list[Case]:
    g = rng(41)
    x = g.uniform(0, 1, (12, 3))
    first = g.uniform(-0.6, 0.6, (4, 3))
    second = g.uniform(-0.6, 0.6, (2, 4))
    out = [case("one-class", "train", [x, first, second], _train(x, first, second, None), **TOL)]
    for nu in [0.25, 0.5]:
        out.append(
            case(f"soft-boundary/nu{nu}", "train", [x, first, second], _train(x, first, second, nu), **TOL, nu=nu)
        )
    return out
