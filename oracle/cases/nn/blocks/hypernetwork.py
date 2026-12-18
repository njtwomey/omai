"""A hypernetwork against torch: a generator writes every weight of a two-layer target, which is run through
torch.func.functional_call, for one condition and for a batch of conditions. The generated vector holds the target's
parameters in the order of their sorted names, as the engine lays them out."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch
from torch import nn
from torch.func import functional_call

REFERENCE: dict[str, str] = {"torch": torch.__version__}

CONDITION = 3


def target() -> nn.Sequential:
    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))


def split(net: nn.Module, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name, parameter in sorted(net.named_parameters()):
        out[name] = flat[offset : offset + parameter.numel()].reshape(parameter.shape)
        offset += parameter.numel()
    return out


class HyperNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.target = target()
        total = sum(p.numel() for p in self.target.parameters())
        self.generator = nn.Sequential(nn.Linear(CONDITION, 8), nn.ReLU(), nn.Linear(8, total))

    def one(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        weights = split(self.target, self.generator(z[None])[0])
        return functional_call(self.target, weights, (x,))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 1:
            return self.one(x, z)
        return torch.stack([self.one(rows, condition) for rows, condition in zip(x, z, strict=True)])


def cases() -> list[Case]:
    g = rng(913)
    torch.manual_seed(913)

    def draw(*shape: int) -> FloatArray:
        return np.asarray(g.normal(size=shape), dtype=np.float64)

    net = HyperNetwork().double()
    # The target's own weights are not used: only the generator's are the hypernetwork's state.
    state = {f"generator.{k}": to_numpy(v) for k, v in net.generator.state_dict().items()}
    out: list[Case] = []
    for name, x, z in (
        ("one-condition", draw(5, 2), draw(CONDITION)),
        ("conditions", draw(4, 5, 2), draw(4, CONDITION)),
    ):
        y = to_numpy(net(to_torch(x), to_torch(z)))
        out.append(case(name, "hypernetwork", [x, z], y, state=state, rtol=1e-11, atol=1e-11))
    return out
