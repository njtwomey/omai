"""Two-tower contrastive training against torch: CLIP and SigLIP losses, Adam, a frozen tower, a learned temperature.

Each tower is a ReLU network with one hidden layer, started from the given weights. The loss is taken over the
whole set of pairs each step (one minibatch), the parameters that are not frozen are moved by torch's Adam, and the log
of the logit scale is a parameter when the temperature is learned. The retrieval, the alignment of the pairs and the gap
between the two views' mean embeddings are computed from the final unit embeddings with numpy.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from omai_oracle.torch_helpers import to_numpy, to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__, "numpy": np.__version__}

Matrix = NDArray[np.float64]
MAX_LOG_SCALE = float(np.log(100.0))


def _tower(g: np.random.Generator, width_in: int, hidden: int, dim: int) -> list[Matrix]:
    """Weights and biases of a network width_in -> hidden -> dim, small and not symmetric."""
    return [
        np.asarray(g.normal(size=(hidden, width_in)), dtype=np.float64) / np.sqrt(width_in),
        np.asarray(g.normal(size=(hidden,)), dtype=np.float64) * 0.1,
        np.asarray(g.normal(size=(dim, hidden)), dtype=np.float64) / np.sqrt(hidden),
        np.asarray(g.normal(size=(dim,)), dtype=np.float64) * 0.1,
    ]


def _forward(x: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    w1, b1, w2, b2 = params
    return torch.relu(x @ w1.T + b1) @ w2.T + b2


def _unit(z: torch.Tensor) -> torch.Tensor:
    return z / torch.clamp(torch.linalg.norm(z, dim=1, keepdim=True), min=1e-12)  # pyright: ignore[reportUnknownMemberType]


def _fit(
    xa: Matrix,
    xb: Matrix,
    a0: list[Matrix],
    b0: list[Matrix],
    loss_kind: str,
    temperature: float | None,
    freeze: str,
    rate: float,
    steps: int,
) -> tuple[Matrix, float, Matrix, Matrix]:
    data_a, data_b = to_torch(xa), to_torch(xb)
    n = xa.shape[0]
    tower_a = [to_torch(w).clone().requires_grad_(freeze != "a") for w in a0]
    tower_b = [to_torch(w).clone().requires_grad_(freeze != "b") for w in b0]
    learned = temperature is None
    log_scale = torch.tensor(float(np.log(1.0 / (0.07 if temperature is None else temperature))), dtype=torch.float64)
    log_scale.requires_grad_(learned)
    bias = torch.tensor(-10.0, dtype=torch.float64, requires_grad=loss_kind == "sigmoid")
    trained: list[torch.Tensor] = [p for p in tower_a + tower_b if p.requires_grad]
    if learned:
        trained.append(log_scale)
    if loss_kind == "sigmoid":
        trained.append(bias)
    opt = torch.optim.Adam(trained, lr=rate)
    labels = torch.arange(n)
    signs = 2.0 * torch.eye(n, dtype=torch.float64) - 1.0
    losses: list[float] = []
    for _ in range(steps):
        za = _unit(_forward(data_a, tower_a))
        zb = _unit(_forward(data_b, tower_b))
        scale = torch.exp(torch.clamp(log_scale, max=MAX_LOG_SCALE))
        logits = (za @ zb.T) * scale
        if loss_kind == "softmax":
            ce = torch.nn.functional.cross_entropy
            loss = 0.5 * (ce(logits, labels) + ce(logits.T, labels))
        else:
            loss = torch.sum(torch.nn.functional.softplus(-signs * (logits + bias))) / n
        losses.append(float(loss.item()))
        opt.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]  (torch types backward loosely)
        opt.step()  # pyright: ignore[reportUnknownMemberType]
    with torch.no_grad():
        za = to_numpy(_unit(_forward(data_a, tower_a)))
        zb = to_numpy(_unit(_forward(data_b, tower_b)))
    temperature_now = float(np.exp(-min(float(log_scale.item()), MAX_LOG_SCALE)))
    return np.asarray(losses, dtype=np.float64), temperature_now, za, zb


def cases() -> list[Case]:
    g = rng(5201)
    n, width_a, width_b, hidden, dim = 12, 4, 3, 6, 3
    latent = np.asarray(g.normal(size=(n, 2)), dtype=np.float64)
    xa = np.concatenate([np.sin(latent), np.cos(latent)], axis=1)
    xb = np.concatenate([0.5 * latent, 0.3 * np.sin(2.0 * latent)[:, :1]], axis=1)
    a0 = _tower(g, width_a, hidden, dim)
    b0 = _tower(g, width_b, hidden, dim)
    settings = [
        ("softmax/learned", "softmax", None, "none", 0.01, 25),
        ("softmax/fixed/freeze-a", "softmax", 0.2, "a", 0.02, 25),
        ("softmax/fixed/freeze-b", "softmax", 0.5, "b", 0.02, 25),
        ("sigmoid/learned", "sigmoid", None, "none", 0.01, 25),
        ("sigmoid/fixed/freeze-a", "sigmoid", 0.1, "a", 0.02, 25),
    ]
    out: list[Case] = []
    for name, loss_kind, temperature, freeze, rate, steps in settings:
        losses, temperature_now, za, zb = _fit(xa, xb, a0, b0, loss_kind, temperature, freeze, rate, steps)
        sim = za @ zb.T
        rows_hit = float(np.mean(np.argmax(sim, axis=1) == np.arange(n)))
        columns_hit = float(np.mean(np.argmax(sim, axis=0) == np.arange(n)))
        retrieval = 0.5 * (rows_hit + columns_hit)
        answer = {
            "losses": losses,
            "temperature": np.asarray([temperature_now]),
            "retrieval": np.asarray([retrieval]),
            "alignment": np.asarray([float(np.mean(np.diag(sim)))]),
            "gap": np.asarray([float(np.linalg.norm(za.mean(axis=0) - zb.mean(axis=0)))]),
            "embeddingsA": za,
            "embeddingsB": zb,
        }
        out.append(
            case(
                name,
                "contrastiveDualEncoder",
                [xa, xb, *a0, *b0],
                answer,
                rtol=1e-6,
                atol=1e-8,
                loss=loss_kind,
                temperature=-1.0 if temperature is None else temperature,
                freeze=freeze,
                learningRate=rate,
                steps=steps,
                hidden=hidden,
                dim=dim,
            )
        )
    return out
