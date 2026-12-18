"""The least-squares Fourier multiplier in numpy.

A known circular convolution is recovered exactly, noisy pairs give the per-frequency complex least-squares solution
(numpy lstsq on each frequency, the ridge as one more row), and applying a multiplier is the FFT, the product and the
inverse FFT on a grid of any length.
"""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

Matrix = NDArray[np.float64]
Complex = NDArray[np.complex128]


def _circular(x: Matrix, kernel: Matrix) -> Matrix:
    n = x.shape[1]
    out = np.zeros_like(x)
    for shift in range(n):
        out += np.roll(x, shift, axis=1) * kernel[shift]
    return out


def _per_frequency(a: Matrix, b: Matrix, ridge: float) -> Complex:
    spectrum_a = np.fft.rfft(a, axis=1)
    spectrum_b = np.fft.rfft(b, axis=1)
    found = np.zeros(spectrum_a.shape[1], dtype=np.complex128)
    for k in range(spectrum_a.shape[1]):
        design = np.concatenate([spectrum_a[:, k], np.asarray([np.sqrt(ridge)])])[:, None]
        target = np.concatenate([spectrum_b[:, k], np.asarray([0.0])])
        solution, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        found[k] = solution[0]
    return found


def _apply(re: Matrix, im: Matrix, x: Matrix) -> Matrix:
    n = x.shape[1]
    half = n // 2 + 1
    multiplier = np.zeros(half, dtype=np.complex128)
    have = min(half, re.size)
    multiplier[:have] = re[:have] + 1j * im[:have]
    return np.asarray(np.fft.irfft(np.fft.rfft(x, axis=1) * multiplier, n=n, axis=1), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(7742)
    out: list[Case] = []
    n = 16
    inputs = np.asarray(g.standard_normal((3, n)), dtype=np.float64)
    kernel = np.asarray(g.standard_normal(n), dtype=np.float64)
    exact = np.fft.rfft(kernel)
    out.append(
        case(
            "fit/convolution",
            "fit",
            [inputs, _circular(inputs, kernel)],
            {"re": np.asarray(exact.real), "im": np.asarray(exact.imag)},
            rtol=1e-8,
            atol=1e-8,
        )
    )
    for ridge in (1e-12, 0.5):
        noisy = _circular(inputs, kernel) + 0.05 * np.asarray(g.standard_normal(inputs.shape), dtype=np.float64)
        found = _per_frequency(inputs, noisy, ridge)
        out.append(
            case(
                f"fit/noisy-{ridge}",
                "fit",
                [inputs, noisy],
                {"re": np.asarray(found.real), "im": np.asarray(found.imag)},
                rtol=1e-8,
                atol=1e-8,
                ridge=ridge,
            )
        )
    re = np.asarray(g.standard_normal(9), dtype=np.float64)
    im = np.asarray(g.standard_normal(9), dtype=np.float64)
    for grid in (8, 16, 24, 17):
        x = np.asarray(g.standard_normal((2, grid)), dtype=np.float64)
        answer = {"values": _apply(re, im, x)}
        out.append(case(f"apply/grid-{grid}", "apply", [re, im, x], answer, rtol=1e-10, atol=1e-10))
    return out
