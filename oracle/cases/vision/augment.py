"""The operations of RandAugment and TrivialAugment against torchvision's functional transforms, and the geometric ones
against `scipy.ndimage.affine_transform` with the map written out about the image centre."""

import numpy as np
import scipy
import torch
import torchvision
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.ndimage import affine_transform
from torchvision.transforms import functional as vision

REFERENCE: dict[str, str] = {
    "torchvision": torchvision.__version__,
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}


def _channels_first(x: FloatArray) -> torch.Tensor:
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def _channels_last(t: torch.Tensor) -> FloatArray:
    return np.asarray(t.numpy().transpose(1, 2, 0), dtype=np.float64)


def _photometric(x: FloatArray, op: str, value: float) -> FloatArray:
    t = _channels_first(x)
    if op == "brightness":
        return _channels_last(vision.adjust_brightness(t, 1 + value))
    if op == "contrast":
        return _channels_last(vision.adjust_contrast(t, 1 + value))
    if op == "colour":
        return _channels_last(vision.adjust_saturation(t, 1 + value))
    if op == "sharpness":
        return _channels_last(vision.adjust_sharpness(t, 1 + value))
    if op == "solarize":
        return _channels_last(vision.solarize(t, value))
    if op == "autocontrast":
        return _channels_last(vision.autocontrast(t))
    bytes_ = (t * 255).round().to(torch.uint8)
    out = vision.posterize(bytes_, int(value)) if op == "posterize" else vision.equalize(bytes_)
    return _channels_last(out) / 255


def _geometric(x: FloatArray, linear: FloatArray, shift: FloatArray) -> FloatArray:
    """The image under q = linear p + t about its centre (x to the right, y down), sampled bilinearly, 0 outside."""
    h, w, c = x.shape
    centre = np.array([w / 2, h / 2])
    t = centre + shift - linear @ centre
    inverse = np.linalg.inv(linear)
    offset = inverse @ (np.array([0.5, 0.5]) - t) - 0.5
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.zeros_like(x)
    for q in range(c):
        out[:, :, q] = affine_transform(
            x[:, :, q], swap @ inverse @ swap, offset=offset[::-1], order=1, mode="grid-constant", cval=0.0
        )
    return out


def cases() -> list[Case]:
    g = rng(2020)
    # Values that are whole 8-bit levels, in a narrowed range so that autocontrast and equalisation have work to do.
    x = np.asarray(g.integers(30, 200, size=(7, 9, 3)), dtype=np.float64) / 255
    out: list[Case] = []
    for op, value in [
        ("brightness", 0.45),
        ("brightness", -0.6),
        ("contrast", 0.7),
        ("contrast", -0.5),
        ("colour", 0.9),
        ("colour", -0.3),
        ("sharpness", 0.8),
        ("sharpness", -0.9),
        ("posterize", 4.0),
        ("posterize", 6.0),
        ("solarize", 0.5),
        ("autocontrast", 0.0),
        ("equalize", 0.0),
    ]:
        output = {"image": _photometric(x, op, value)}
        out.append(case(f"{op}/{value}", "augment", [x], output, rtol=1e-6, atol=1e-6, op=op, value=value))
    angle = np.deg2rad(25.0)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for op, value, linear, shift in [
        ("rotate", 25.0, turn, np.zeros(2)),
        ("shearX", 0.3, np.array([[1.0, 0.3], [0.0, 1.0]]), np.zeros(2)),
        ("shearY", -0.2, np.array([[1.0, 0.0], [-0.2, 1.0]]), np.zeros(2)),
        ("translateX", 2.0, np.eye(2), np.array([2.0, 0.0])),
        ("translateY", -1.5, np.eye(2), np.array([0.0, -1.5])),
    ]:
        output = {"image": _geometric(x, linear, shift)}
        out.append(case(f"{op}/{value}", "augment", [x], output, rtol=1e-10, atol=1e-10, op=op, value=value))
    return out
