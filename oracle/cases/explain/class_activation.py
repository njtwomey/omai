"""Class activation maps against torch autograd: Grad-CAM++ from true derivatives of exp(score), and the plain CAM.

Grad-CAM++ weights each cell's positive gradient by alpha = y'' / (2 y'' + sum(A) y''') for y = exp(score). Here the
second and third derivatives with respect to every activation are taken by torch's autograd through a ReLU tail
(piecewise linear, so they are exact), not through the closed form the library uses. The class activation map of Zhou
et al. is the einsum of the class weights and the features in numpy.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__, "numpy": np.__version__}

CHANNELS = 3
SIDE = 4


def _head(images: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    conv = torch.nn.functional.conv2d(images.reshape(-1, 1, SIDE, SIDE), kernel, bias, padding=1)
    return torch.relu(conv)


def _tail(a: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    hidden = torch.relu(a.reshape(a.shape[0], -1) @ w1 + b1)
    return hidden @ w2 + b2


def _element(grad: torch.Tensor, e: int) -> torch.Tensor:
    return grad.reshape(-1)[e]


def _maps(
    images: FloatArray,
    weights: list[FloatArray],
    target: int,
    positive: bool,
) -> NDArray[np.float64]:
    kernel, bias, w1, b1, w2, b2 = (to_torch(w) for w in weights)
    out: list[NDArray[np.float64]] = []
    for image in images:
        a = _head(to_torch(image), kernel, bias).detach().requires_grad_(True)
        score = _tail(a, w1, b1, w2, b2)[0, target]
        gradient = torch.autograd.grad(score, a)[0].reshape(CHANNELS, SIDE * SIDE)
        exp_score = torch.exp(_tail(a, w1, b1, w2, b2)[0, target])
        first = torch.autograd.grad(exp_score, a, create_graph=True)[0]
        second = np.zeros(CHANNELS * SIDE * SIDE)
        third = np.zeros(CHANNELS * SIDE * SIDE)
        for e in range(CHANNELS * SIDE * SIDE):
            d2 = torch.autograd.grad(_element(first, e), a, create_graph=True, retain_graph=True)[0]
            d3 = torch.autograd.grad(_element(d2, e), a, retain_graph=True)[0]
            second[e] = float(_element(d2, e).item())
            third[e] = float(_element(d3, e).item())
        cells = a.detach().reshape(CHANNELS, SIDE * SIDE).numpy()
        d2m = second.reshape(CHANNELS, SIDE * SIDE)
        d3m = third.reshape(CHANNELS, SIDE * SIDE)
        denominator = 2.0 * d2m + cells.sum(axis=1, keepdims=True) * d3m
        safe = np.where(denominator != 0.0, denominator, 1.0)
        alpha = np.where(denominator != 0.0, d2m / safe, 0.0)
        channel_weights = (alpha * np.maximum(gradient.numpy(), 0.0)).sum(axis=1)
        cam = (channel_weights[:, None] * cells).sum(axis=0)
        out.append(np.maximum(cam, 0.0) if positive else cam)
    return np.asarray(out, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(5301)
    n = 2
    images = np.asarray(g.normal(size=(n, SIDE * SIDE)), dtype=np.float64)
    kernel = np.asarray(g.normal(size=(CHANNELS, 1, 3, 3)), dtype=np.float64) * 0.5
    bias = np.asarray(g.normal(size=(CHANNELS,)), dtype=np.float64) * 0.1
    w1 = np.asarray(g.normal(size=(CHANNELS * SIDE * SIDE, 6)), dtype=np.float64) / 4.0
    b1 = np.asarray(g.normal(size=(6,)), dtype=np.float64) * 0.1
    w2 = np.asarray(g.normal(size=(6, 2)), dtype=np.float64)
    b2 = np.asarray(g.normal(size=(2,)), dtype=np.float64) * 0.1
    network = [kernel, bias, w1, b1, w2, b2]
    out: list[Case] = []
    for target in (0, 1):
        for positive in (True, False):
            maps = _maps(images, network, target, positive)
            name = f"gradcampp/target-{target}/{'relu' if positive else 'signed'}"
            out.append(case(name, "gradCamPlusPlus", [*network, images], {"maps": maps}, target=target, relu=positive))
    features = np.asarray(g.normal(size=(CHANNELS, 4, 5)), dtype=np.float64)
    class_weights = np.asarray(g.normal(size=(CHANNELS,)), dtype=np.float64)
    reference = np.einsum("c,chw->hw", class_weights, features)
    out.append(case("cam/3x4x5", "classActivationMap", [features, class_weights], {"map": reference}))
    return out
