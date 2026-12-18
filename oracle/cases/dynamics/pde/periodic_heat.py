"""The periodic heat equation in the Fourier basis, in numpy and scipy.

A Fourier series is evaluated on a grid and at points by the direct sum of its terms, the solution at a time is
the pseudo-spectral one (FFT of the grid values, each frequency decayed by exp(-D (2 pi k)^2 t), inverse FFT), and the
physics-informed multiplier of each mode is the minimiser of the loss written out as stacked residual rows (the data,
the backward-Euler equation at each level and the ridge) solved by numpy lstsq, which does not use the sufficient
statistics the library's normal equations are built from.
"""

import numpy as np
import scipy
from numpy.typing import NDArray
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}

Matrix = NDArray[np.float64]


def _direct(mean: Matrix, cosines: Matrix, sines: Matrix, x: Matrix) -> Matrix:
    modes = np.arange(1, cosines.shape[1] + 1, dtype=np.float64)
    angle = 2 * np.pi * np.outer(modes, x)
    return np.asarray(mean[:, None] + cosines @ np.cos(angle) + sines @ np.sin(angle), dtype=np.float64)


def _grid(n: int) -> Matrix:
    return np.asarray(np.arange(n, dtype=np.float64) / n, dtype=np.float64)


def _solution(mean: Matrix, cosines: Matrix, sines: Matrix, n: int, diffusivity: float, time: float) -> Matrix:
    values = _direct(mean, cosines, sines, _grid(n))
    spectrum = np.fft.rfft(values, axis=1)
    k = np.arange(spectrum.shape[1], dtype=np.float64)
    decay = np.exp(-diffusivity * (2 * np.pi * k) ** 2 * time)
    return np.asarray(np.fft.irfft(spectrum * decay, n=n, axis=1), dtype=np.float64)


def _multiplier_of_mode(
    k: int,
    levels: int,
    dt: float,
    diffusivity: float,
    weight: float,
    ridge: float,
    train: tuple[Matrix, Matrix, Matrix, Matrix] | None,
    virtual: tuple[Matrix, Matrix] | None,
) -> Matrix:
    """The multipliers m_1..m_J of mode k (index from 0) by least squares on stacked residual rows."""
    rows: list[Matrix] = []
    targets: list[float] = []
    if train is not None:
        in_cos, in_sin, out_cos, out_sin = train
        for coefficient, target in zip(
            np.concatenate([in_cos[:, k], in_sin[:, k]]), np.concatenate([out_cos[:, k], out_sin[:, k]]), strict=True
        ):
            row = np.zeros(levels)
            row[levels - 1] = coefficient
            rows.append(row)
            targets.append(float(target))
    if virtual is not None and weight > 0:
        v_cos, v_sin = virtual
        rate = diffusivity * (2 * np.pi * (k + 1)) ** 2
        for coefficient in np.concatenate([v_cos[:, k], v_sin[:, k]]):
            scale = np.sqrt(weight * dt) * coefficient
            for j in range(levels):
                row = np.zeros(levels)
                row[j] = scale * (1 / dt + rate)
                if j > 0:
                    row[j - 1] = -scale / dt
                rows.append(row)
                targets.append(float(scale / dt) if j == 0 else 0.0)
    for j in range(levels):
        row = np.zeros(levels)
        row[j] = np.sqrt(ridge)
        rows.append(row)
        targets.append(0.0)
    solution, _, _, _ = np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)
    return np.asarray(solution, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(5318)
    out: list[Case] = []
    modes = 5
    count = 4
    mean = np.asarray(g.standard_normal(count), dtype=np.float64)
    cosines = np.asarray(g.standard_normal((count, modes)), dtype=np.float64)
    sines = np.asarray(g.standard_normal((count, modes)), dtype=np.float64)
    for n in (16, 33):
        out.append(
            case(
                f"evaluate/grid-{n}",
                "grid",
                [mean, cosines, sines],
                {"values": _direct(mean, cosines, sines, _grid(n))},
                rtol=1e-12,
                atol=1e-12,
                n=n,
            )
        )
    points = np.sort(np.asarray(g.uniform(0, 1, size=9), dtype=np.float64))
    out.append(
        case(
            "evaluate/points",
            "points",
            [mean, cosines, sines, points],
            {"values": _direct(mean, cosines, sines, points)},
            rtol=1e-12,
            atol=1e-12,
        )
    )
    for diffusivity, time in ((0.01, 1.0), (0.05, 0.3)):
        out.append(
            case(
                f"solution/{diffusivity}-{time}",
                "solution",
                [mean, cosines, sines],
                {"values": _solution(mean, cosines, sines, 32, diffusivity, time)},
                rtol=1e-11,
                atol=1e-11,
                n=32,
                diffusivity=diffusivity,
                time=time,
            )
        )
    train_count = 6
    modes = 6
    t_in_cos = np.asarray(g.standard_normal((train_count, modes)), dtype=np.float64)
    t_in_sin = np.asarray(g.standard_normal((train_count, modes)), dtype=np.float64)
    decay = np.exp(-0.02 * (2 * np.pi * np.arange(1, modes + 1)) ** 2 * 0.5)
    t_out_cos = t_in_cos * decay + 0.01 * np.asarray(g.standard_normal((train_count, modes)), dtype=np.float64)
    t_out_sin = t_in_sin * decay + 0.01 * np.asarray(g.standard_normal((train_count, modes)), dtype=np.float64)
    v_cos = np.asarray(g.standard_normal((8, modes)), dtype=np.float64)
    v_sin = np.asarray(g.standard_normal((8, modes)), dtype=np.float64)
    levels = 7
    diffusivity = 0.02
    time = 0.5
    variants: list[tuple[str, float, bool, bool]] = [
        ("both", 1.0, True, True),
        ("data-only", 0.0, True, True),
        ("residual-only", 2.5, False, True),
        ("small-weight", 0.05, True, True),
    ]
    for name, weight, use_train, use_virtual in variants:
        train = (t_in_cos, t_in_sin, t_out_cos, t_out_sin) if use_train else None
        virtual = (v_cos, v_sin) if use_virtual else None
        paths = np.stack(
            [
                _multiplier_of_mode(k, levels, time / levels, diffusivity, weight, 1e-10, train, virtual)
                for k in range(modes)
            ],
            axis=1,
        )
        out.append(
            case(
                f"physics-informed/{name}",
                "informed",
                [t_in_cos, t_in_sin, t_out_cos, t_out_sin, v_cos, v_sin],
                {"multipliers": paths, "final": paths[-1]},
                rtol=1e-6,
                atol=1e-8,
                weight=weight,
                useTrain=use_train,
                levels=levels,
                diffusivity=diffusivity,
                time=time,
            )
        )
    return out
