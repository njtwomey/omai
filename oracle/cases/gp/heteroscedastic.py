"""The heteroscedastic Gaussian process against the direct optimum of what its EM raises: scipy maximises the log
marginal likelihood of the targets under a noise variance per row plus the Gaussian-process prior of the log noise,
with the noise written as `prior + L u` for the Cholesky factor L of the noise kernel's matrix, so u is standard
normal."""

from dataclasses import dataclass

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}


def _rbf(a: FloatArray, b: FloatArray, length: float) -> FloatArray:
    squared = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return np.asarray(np.exp(-squared / (2 * length**2)), dtype=np.float64)


@dataclass(frozen=True)
class _Problem:
    gram: FloatArray
    factor: FloatArray
    y: FloatArray
    prior: float

    def negative(self, u: FloatArray) -> tuple[float, FloatArray]:
        noise = np.exp(self.prior + self.factor @ u)
        total = self.gram + np.diag(noise)
        lower = np.linalg.cholesky(total)
        alpha = np.asarray(cho_solve((lower, True), self.y), dtype=np.float64)
        inverse = np.asarray(cho_solve((lower, True), np.eye(self.y.size)), dtype=np.float64)
        marginal = -0.5 * self.y @ alpha - np.sum(np.log(np.diag(lower))) - 0.5 * self.y.size * np.log(2 * np.pi)
        by_noise = 0.5 * noise * (alpha**2 - np.diag(inverse))
        return float(-marginal + 0.5 * u @ u), np.asarray(-self.factor.T @ by_noise + u, dtype=np.float64)


def cases() -> list[Case]:
    g = rng(1998)
    out: list[Case] = []
    for name, n, length, noise_length, alpha in [("ramp", 30, 0.3, 0.4, 0.2), ("step", 40, 0.25, 0.2, 0.1)]:
        x = np.sort(g.uniform(0, 1, size=(n, 1)), axis=0)
        sd = 0.05 + 0.8 * x[:, 0] if name == "ramp" else np.where(x[:, 0] > 0.5, 0.7, 0.1)
        y = np.sin(2 * np.pi * x[:, 0]) + sd * g.normal(size=n)
        centred = np.asarray(y - y.mean(), dtype=np.float64)
        gram = _rbf(x, x, length)
        noise_gram = _rbf(x, x, noise_length) + 1e-6 * np.eye(n)
        factor = np.asarray(np.linalg.cholesky(noise_gram), dtype=np.float64)
        prior = float(np.log(alpha))
        problem = _Problem(gram, factor, centred, prior)
        best = minimize(problem.negative, np.zeros(n), jac=True, method="BFGS", options={"gtol": 1e-10})
        u = np.asarray(best.x, dtype=np.float64)
        log_noise = np.asarray(prior + factor @ u, dtype=np.float64)
        weights = np.asarray(solve_triangular(factor, u, lower=True, trans="T"), dtype=np.float64)
        q = np.linspace(0.02, 0.98, 9)[:, None]
        mean = _rbf(q, x, length) @ np.linalg.solve(gram + np.diag(np.exp(log_noise)), centred) + y.mean()
        noise_std = np.exp(0.5 * (prior + _rbf(q, x, noise_length) @ weights))
        output = {
            "logMarginalLikelihood": np.asarray([-float(best.fun) + 0.5 * float(u @ u)]),
            "logNoise": log_noise,
            "mean": np.asarray(mean, dtype=np.float64),
            "noiseStd": np.asarray(noise_std, dtype=np.float64),
        }
        out.append(
            case(
                name,
                "fit",
                [x, y, q],
                output,
                rtol=1e-4,
                atol=1e-4,
                length=length,
                noiseLength=noise_length,
                alpha=alpha,
            )
        )
    return out
