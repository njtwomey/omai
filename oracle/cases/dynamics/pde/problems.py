"""The exact solution of Burgers' equation from -sin(pi x), against scipy's adaptive quadrature of the Cole-Hopf
integrals. The exponent is large at small viscosity, so both integrals are taken relative to its largest value."""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray
from scipy.integrate import quad

REFERENCE: dict[str, str] = {"scipy": scipy.__version__}


def _solution(x: float, t: float, nu: float) -> float:
    spread = float(np.sqrt(2 * nu * t))
    grid = np.linspace(-30.0, 30.0, 20001)

    def exponent(z: float) -> float:
        return float(-np.cos(np.pi * (x - spread * z)) / (2 * np.pi * nu) - 0.5 * z * z)

    values = -np.cos(np.pi * (x - spread * grid)) / (2 * np.pi * nu) - 0.5 * grid * grid
    top = float(np.max(values))
    peak = float(grid[int(np.argmax(values))])

    def weight(z: float) -> float:
        return float(np.exp(exponent(z) - top))

    def numerator(z: float) -> float:
        return float(-np.sin(np.pi * (x - spread * z))) * weight(z)

    above = quad(numerator, -30.0, 30.0, points=[peak], limit=500, epsabs=1e-13, epsrel=1e-13)[0]
    below = quad(weight, -30.0, 30.0, points=[peak], limit=500, epsabs=1e-13, epsrel=1e-13)[0]
    return above / below


def _solutions(points: FloatArray, nu: float) -> FloatArray:
    return np.asarray([_solution(float(x), float(t), nu) for x, t in points], dtype=np.float64)


def cases() -> list[Case]:
    xs = [-0.8, -0.3, -0.02, 0.0, 0.05, 0.5, 0.9]
    ts = [0.05, 0.3, 0.6, 1.0]
    points = np.asarray([[x, t] for x in xs for t in ts], dtype=np.float64)
    out: list[Case] = []
    for name, nu in [("sharp", 0.01 / float(np.pi)), ("smooth", 0.1)]:
        out.append(case(name, "burgers", [points], {"u": _solutions(points, nu)}, rtol=1e-8, atol=1e-8, nu=nu))
    return out
