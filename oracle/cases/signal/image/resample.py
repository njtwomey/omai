"""Image resampling against Pillow's `Image.resize` (its float mode, so nothing is rounded to bytes) and OpenCV's
`INTER_AREA`. Pillow holds pixels and OpenCV holds area weights in single precision, so values are held to 1e-6;
inputs are multiples of 1/256, which both hold exactly."""

import cv2
import numpy as np
import PIL
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from PIL import Image

REFERENCE: dict[str, str] = {"Pillow": PIL.__version__, "opencv": cv2.__version__}

SINGLE = {"rtol": 1e-6, "atol": 1e-6}
FILTERS: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming": Image.Resampling.HAMMING,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

# (input [h, w], output [h, w]): shrinking, enlarging, one of each, and a shrink by a whole factor.
SIZES: list[tuple[tuple[int, int], tuple[int, int]]] = [
    ((17, 23), (5, 7)),
    ((6, 5), (13, 11)),
    ((10, 20), (15, 7)),
    ((16, 24), (4, 6)),
]

# No edge of an output pixel falls on an input pixel's centre, where the box kernel would turn on rounding.
BOXES: list[tuple[float, float, float, float]] = [(2.0, 1.0, 14.0, 9.0), (0.75, 2.25, 11.25, 10.25)]


def tied(size: int, out: int) -> bool:
    return any((2 * o + 1) * size % (2 * out) == 0 for o in range(out))


def pillow(
    image: FloatArray, size: tuple[int, int], name: str, box: tuple[float, float, float, float] | None
) -> FloatArray:
    source = Image.fromarray(image.astype(np.float32), mode="F")
    out = source.resize((size[1], size[0]), resample=FILTERS[name], box=box)
    return np.asarray(out, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(20261217)
    out: list[Case] = []
    for (h, w), size in SIZES:
        image = g.integers(0, 256, (h, w)).astype(np.float64) / 256
        for name in FILTERS:
            if name == "nearest" and (tied(h, size[0]) or tied(w, size[1])):
                continue  # A centre that lands between two pixels goes either way by rounding.
            expected = pillow(image, size, name, None)
            out.append(
                case(
                    f"{name}/{h}x{w}-{size[0]}x{size[1]}",
                    "resample",
                    [image],
                    expected,
                    **SINGLE,
                    size=size,
                    method=name,
                )
            )
    image = g.integers(0, 256, (12, 16)).astype(np.float64) / 256
    for i, box in enumerate(BOXES):
        for name in ("bilinear", "bicubic", "lanczos", "box"):
            expected = pillow(image, (5, 8), name, box)
            out.append(
                case(f"{name}/box{i}", "resample", [image], expected, **SINGLE, size=(5, 8), method=name, box=list(box))
            )
    colour = g.integers(0, 256, (9, 11, 3)).astype(np.float64) / 256
    planes = [pillow(colour[:, :, k], (4, 5), "lanczos", None) for k in range(3)]
    out.append(
        case("lanczos/colour", "resample", [colour], np.stack(planes, axis=2), **SINGLE, size=(4, 5), method="lanczos")
    )
    for (h, w), size in SIZES:
        if (size[0] <= h) != (size[1] <= w):
            continue  # OpenCV falls back to a linear rule when one side grows and the other shrinks.
        image = g.integers(0, 256, (h, w)).astype(np.float64) / 256
        expected = np.asarray(cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA), dtype=np.float64)
        out.append(
            case(f"area/{h}x{w}-{size[0]}x{size[1]}", "resample", [image], expected, **SINGLE, size=size, method="area")
        )
    return out
