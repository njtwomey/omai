"""Bringing pictures to a shape: Pillow's `ImageOps.pad` (letterbox) and `ImageOps.fit` (cover and crop) in its float
mode, and torchvision's `center_crop`."""

from typing import Any

import numpy as np
import PIL
import torch
import torchvision
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from PIL import Image, ImageOps
from torchvision.transforms import functional

REFERENCE: dict[str, str] = {"Pillow": PIL.__version__, "torchvision": torchvision.__version__}

EXACT = {"rtol": 1e-12, "atol": 1e-12}
SINGLE = {"rtol": 1e-6, "atol": 1e-6}
METHODS: dict[str, Image.Resampling] = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

# (input [h, w], output [h, w]): wider, taller, the same proportions, and rounding halves.
SHAPES: list[tuple[tuple[int, int], tuple[int, int]]] = [
    ((10, 24), (16, 16)),
    ((25, 9), (16, 16)),
    ((8, 12), (16, 24)),
    ((15, 6), (10, 9)),
    ((7, 16), (12, 20)),
]

CENTERINGS: list[tuple[float, float]] = [(0.5, 0.5), (0.0, 1.0), (0.3, 0.2)]


def float_image(image: FloatArray) -> Image.Image:
    return Image.fromarray(image.astype(np.float32), mode="F")


def cases() -> list[Case]:
    g = rng(20261218)
    out: list[Case] = []
    for (h, w), (oh, ow) in SHAPES:
        image = g.integers(0, 256, (h, w)).astype(np.float64) / 256
        for name, method in METHODS.items():
            for i, centering in enumerate(CENTERINGS):
                key = f"{h}x{w}-{oh}x{ow}/{name}/{i}"
                options: dict[str, Any] = {"size": [oh, ow], "method": name, "centering": list(centering)}
                padded = ImageOps.pad(float_image(image), (ow, oh), method=method, color=0.25, centering=centering)  # pyright: ignore[reportArgumentType]
                out.append(
                    case(
                        f"pad/{key}",
                        "letterbox",
                        [image],
                        np.asarray(padded, dtype=np.float64),
                        **SINGLE,
                        fill=0.25,
                        **options,
                    )
                )
                fitted = ImageOps.fit(float_image(image), (ow, oh), method=method, centering=centering)
                out.append(
                    case(f"fit/{key}", "coverCrop", [image], np.asarray(fitted, dtype=np.float64), **SINGLE, **options)
                )
    image = g.random((9, 12, 3))
    planes = torch.from_numpy(image).permute(2, 0, 1)
    for oh, ow in [(5, 6), (4, 7), (13, 12), (9, 16), (14, 5), (12, 15)]:
        cropped = functional.center_crop(planes, [oh, ow]).permute(1, 2, 0).numpy()
        out.append(case(f"center_crop/{oh}x{ow}", "cropToShape", [image], cropped, **EXACT, size=[oh, ow]))
    return out
