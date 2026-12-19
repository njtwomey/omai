"""Image augmentations against torchvision: the affine matrix and warp (bilinear, zeros outside), and the operations
of RandAugment with their strength levels, all on float64 images. torchvision takes greys with 0.2989 for red where omai
uses BT.601's 0.299, so the colour and contrast operations are held to 2e-4."""

from typing import Any

import numpy as np
import torch
import torchvision
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from torchvision.transforms import InterpolationMode, functional
from torchvision.transforms.autoaugment import (
    RandAugment,
    TrivialAugmentWide,
    _apply_op,  # pyright: ignore[reportPrivateUsage]
)

REFERENCE: dict[str, str] = {"torchvision": torchvision.__version__}

EXACT = {"rtol": 1e-12, "atol": 1e-12}
CLOSE = {"rtol": 1e-10, "atol": 1e-10}
GREYS = {"rtol": 0.0, "atol": 2e-4}

WARPS: list[tuple[float, tuple[int, int], float, tuple[float, float]]] = [
    (0.0, (2, -1), 1.0, (0.0, 0.0)),
    (30.0, (0, 0), 1.0, (0.0, 0.0)),
    (-75.0, (1, 2), 0.8, (0.0, 0.0)),
    (10.0, (0, 0), 1.3, (15.0, 0.0)),
    (45.0, (-3, 1), 0.9, (-10.0, 20.0)),
]

# (omai name, torchvision name, strength, tolerance)
OPERATIONS: list[tuple[str, str, float, dict[str, float]]] = [
    ("shearX", "ShearX", 0.21, CLOSE),
    ("shearY", "ShearY", -0.17, CLOSE),
    ("translateX", "TranslateX", 3.7, CLOSE),
    ("translateY", "TranslateY", -2.4, CLOSE),
    ("rotate", "Rotate", 27.0, CLOSE),
    ("rotate", "Rotate", -12.0, CLOSE),
    ("brightness", "Brightness", 0.45, EXACT),
    ("brightness", "Brightness", -0.6, EXACT),
    ("color", "Color", 0.7, GREYS),
    ("color", "Color", -0.9, GREYS),
    ("contrast", "Contrast", 0.5, GREYS),
    ("contrast", "Contrast", -0.3, GREYS),
    ("sharpness", "Sharpness", 0.8, CLOSE),
    ("sharpness", "Sharpness", -0.9, CLOSE),
    ("solarize", "Solarize", 0.55, EXACT),
    ("autoContrast", "AutoContrast", 0.0, CLOSE),
]


def channels_last(image: torch.Tensor) -> FloatArray:
    return image.permute(1, 2, 0).numpy().astype(np.float64)


def single_precision_space(wide: bool = False) -> dict[str, tuple[torch.Tensor, bool]]:
    """The strengths of torchvision's levels in single precision, whatever default another case module left behind:
    RandAugment's, or TrivialAugment's wide ones."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        if wide:
            return TrivialAugmentWide()._augmentation_space(31)  # pyright: ignore[reportPrivateUsage]
        return RandAugment()._augmentation_space(31, (32, 40))  # pyright: ignore[reportPrivateUsage]
    finally:
        torch.set_default_dtype(previous)


def cases() -> list[Case]:
    g = rng(5150)
    out: list[Case] = []
    # Values away from 0 and 1, so auto contrast has something to stretch.
    pixels = g.uniform(0.1, 0.9, (9, 12, 3))
    image = torch.from_numpy(pixels).permute(2, 0, 1)
    h, w = 9, 12
    for i, (angle, translate, scale, shear) in enumerate(WARPS):
        matrix = functional._get_inverse_affine_matrix(  # pyright: ignore[reportPrivateUsage]
            [w / 2, h / 2], angle, list(translate), scale, list(shear), inverted=False
        )
        options: dict[str, Any] = {"angle": angle, "translate": list(translate), "scale": scale, "shear": list(shear)}
        square = np.array([*matrix, 0.0, 0.0, 1.0], dtype=np.float64).reshape(3, 3)
        out.append(case(f"affineMatrix/{i}", "affineMatrix", [], square, **EXACT, size=[h, w], **options))
        warped = functional.affine(
            image, angle, list(translate), scale, list(shear), interpolation=InterpolationMode.BILINEAR
        )
        out.append(case(f"warpImage/{i}", "warpImage", [pixels], channels_last(warped), **CLOSE, **options))
    for i, (name, theirs, magnitude, tolerance) in enumerate(OPERATIONS):
        result = _apply_op(image, theirs, magnitude, InterpolationMode.BILINEAR, None)
        out.append(
            case(
                f"augmentImage/{name}/{i}",
                "augmentImage",
                [pixels],
                channels_last(result),
                **tolerance,
                operation=name,
                magnitude=magnitude,
            )
        )
    levels = np.floor(pixels * 255)
    bytes_image = torch.from_numpy(levels.astype(np.uint8)).permute(2, 0, 1)
    for bits in [2, 5, 7]:
        posterised = functional.posterize(bytes_image, bits)
        out.append(
            case(f"posterize/{bits}", "posterize", [levels / 255], channels_last(posterised) / 255, **EXACT, bits=bits)
        )
    # The strengths of the levels, on a 32 by 40 image with torchvision's 31 levels.
    space = single_precision_space()
    names = ["ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate", "Brightness", "Color", "Contrast", "Sharpness"]
    for level in [0, 9, 17, 30]:
        values = [float(space[n][0][level]) for n in names]
        values.append(float(space["Posterize"][0][level]))
        values.append(float(space["Solarize"][0][level]) / 255)
        # torchvision keeps the strengths in single precision.
        out.append(case(f"magnitudes/{level}", "magnitudes", [], np.array(values), rtol=1e-6, atol=1e-6, level=level))
    # TrivialAugment's wide space, whose shifts are in pixels whatever the size.
    wide = single_precision_space(wide=True)
    for level in [0, 9, 17, 30]:
        values = [float(wide[n][0][level]) for n in names]
        values.append(float(wide["Posterize"][0][level]))
        values.append(float(wide["Solarize"][0][level]) / 255)
        out.append(
            case(f"wideMagnitudes/{level}", "wideMagnitudes", [], np.array(values), rtol=1e-6, atol=1e-6, level=level)
        )
    return out
