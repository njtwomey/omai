"""Activation patterns and the affine map of a rectifier network at given inputs, from torch: the patterns are the
signs of the rectifiers' outputs, the slopes the autograd Jacobian at each input, the offsets what is left of the
output."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch
from torch import nn
from torch.autograd.functional import jacobian

REFERENCE: dict[str, str] = {"torch": torch.__version__}


def dense() -> nn.Sequential:
    return nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 5), nn.LeakyReLU(0.1), nn.Linear(5, 2))


def convolutional() -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(8, 3))


def read(net: nn.Sequential, x: torch.Tensor) -> dict[str, object]:
    on: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(lambda _layer, _inputs, output: on.append(output.detach().flatten(1) > 0))
        for layer in net
        if isinstance(layer, nn.ReLU | nn.LeakyReLU)
    ]
    y = net(x).detach()
    for hook in hooks:
        hook.remove()
    slopes: list[torch.Tensor] = []
    offsets: list[torch.Tensor] = []
    for row, out in zip(x, y, strict=True):

        def alone(one: torch.Tensor) -> torch.Tensor:
            return net(one[None])[0]

        slope = jacobian(alone, row).detach().reshape(out.numel(), row.numel())
        slopes.append(slope)
        offsets.append(out - slope @ row.flatten())
    return {
        "patterns": to_numpy(torch.cat(on, dim=1)),
        "slopes": to_numpy(torch.stack(slopes)),
        "offsets": to_numpy(torch.stack(offsets)),
    }


def cases() -> list[Case]:
    g = rng(917)
    torch.manual_seed(917)

    def draw(*shape: int) -> FloatArray:
        return np.asarray(g.normal(size=shape), dtype=np.float64)

    out: list[Case] = []
    builds: tuple[tuple[str, nn.Sequential, FloatArray], ...] = (
        ("dense", dense(), draw(40, 3)),
        ("convolutional", convolutional(), draw(6, 1, 4, 4)),
    )
    for name, net, x in builds:
        net = net.double()
        state = {k: to_numpy(v) for k, v in net.state_dict().items()}
        out.append(case(name, "linear_regions", [x], read(net, to_torch(x)), state=state, rtol=1e-11, atol=1e-11))
    return out
