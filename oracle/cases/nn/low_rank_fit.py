"""Low-rank fits of a target matrix against torch: SGD and Adam on the two factors, and the product's spectrum.

The loss is half the squared Frobenius error of the scaled product, the factors start where the case says (a LoRA start,
given, or the PiSSA split of the target's singular triples) and torch's own optimisers take the steps. The Eckart-Young
floor and the spectrum of the product come from numpy's SVD.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from omai_oracle.torch_helpers import to_numpy, to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__, "numpy": np.__version__}

Matrix = NDArray[np.float64]


def _scale(kind: str, alpha: float, rank: int) -> float:
    return alpha / rank if kind == "inverse" else alpha / float(np.sqrt(rank))


def _pissa(target: Matrix, rank: int, scale: float) -> tuple[Matrix, Matrix]:
    u, s, vh = np.linalg.svd(target, full_matrices=False)
    root = np.sqrt(s[:rank] / abs(scale))
    return (vh[:rank] * root[:, None]), (u[:, :rank] * root * np.sign(scale))


def _fit(
    target: Matrix, a0: Matrix, b0: Matrix, scale: float, optimiser: str, rate: float, steps: int
) -> tuple[Matrix, Matrix, Matrix]:
    w = to_torch(target)
    a = to_torch(a0).clone().requires_grad_(True)
    b = to_torch(b0).clone().requires_grad_(True)
    opt = torch.optim.Adam([a, b], lr=rate) if optimiser == "adam" else torch.optim.SGD([a, b], lr=rate)
    losses: list[float] = []
    for step in range(steps + 1):
        loss = 0.5 * torch.sum((scale * (b @ a) - w) ** 2)
        losses.append(float(loss.item()))
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]  (torch types backward loosely)
        opt.step()  # pyright: ignore[reportUnknownMemberType]
    return np.asarray(losses, dtype=np.float64), to_numpy(a.detach()), to_numpy(b.detach())


def cases() -> list[Case]:
    g = rng(5101)
    out: list[Case] = []
    m, n = 7, 9
    u, _ = np.linalg.qr(np.asarray(g.normal(size=(m, m)), dtype=np.float64))
    v, _ = np.linalg.qr(np.asarray(g.normal(size=(n, n)), dtype=np.float64))
    sigma = 1.0 / np.arange(1, m + 1, dtype=np.float64)
    target = (u * sigma) @ v[:, :m].T
    singular = np.linalg.svd(target, compute_uv=False)
    settings = [
        ("lora/inverse/adam", "lora", "inverse", "adam", 0.02, 3, 40),
        ("lora/inverse-sqrt/sgd", "lora", "inverse-sqrt", "sgd", 0.4, 3, 40),
        ("lora/inverse/sgd", "lora", "inverse", "sgd", 0.8, 2, 40),
        ("pissa/inverse/sgd", "pissa", "inverse", "sgd", 0.2, 3, 25),
        ("pissa/inverse-sqrt/sgd", "pissa", "inverse-sqrt", "sgd", 0.3, 4, 25),
    ]
    for name, init, kind, optimiser, rate, rank, steps in settings:
        scale = _scale(kind, 2.0, rank)
        if init == "pissa":
            a0, b0 = _pissa(target, rank, scale)
        else:
            bound = 1.0 / np.sqrt(n)
            a0 = np.asarray(g.uniform(-bound, bound, size=(rank, n)), dtype=np.float64)
            b0 = np.zeros((m, rank))
        losses, a, b = _fit(target, a0, b0, scale, optimiser, rate, steps)
        spectrum = np.linalg.svd(scale * (b @ a), compute_uv=False)[:rank]
        floor = 0.5 * float(np.sum(singular[rank:] ** 2))
        answer = {
            "losses": losses,
            "spectrum": spectrum,
            "floor": np.asarray([floor]),
            "scale": np.asarray([scale]),
            "targetSpectrum": singular,
        }
        out.append(
            case(
                name,
                "lowRankFit",
                [target, a0, b0],
                answer,
                rtol=1e-7,
                atol=1e-9,
                init=init,
                scale=kind,
                alpha=2.0,
                optimiser=optimiser,
                learningRate=rate,
                rank=rank,
                steps=steps,
            )
        )
    return out
