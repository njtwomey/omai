"""Kennedy and O'Hagan's two-fidelity Gaussian process at given hyperparameters, written out in numpy: each fidelity's
values less its own mean, both divided by the root mean square of the centred values, one joint Gaussian, and the
posterior of the expensive and of the cheap function at new points."""

import numpy as np
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}


def _rbf(a: FloatArray, b: FloatArray, length: float, variance: float) -> FloatArray:
    distances = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return np.asarray(variance * np.exp(-0.5 * distances / length**2), dtype=np.float64)


def _posterior(
    low_x: FloatArray,
    low_y: FloatArray,
    high_x: FloatArray,
    high_y: FloatArray,
    queries: FloatArray,
    theta: tuple[float, float, float, float, float],
    alpha: float,
) -> dict[str, FloatArray]:
    low_length, low_variance, length, variance, rho = theta
    low_mean, high_mean = float(np.mean(low_y)), float(np.mean(high_y))
    centred = np.concatenate([low_y - low_mean, high_y - high_mean])
    scale = float(np.sqrt(np.mean(centred**2)))
    values = centred / scale
    x = np.concatenate([low_x, high_x])
    a = np.concatenate([np.ones(len(low_x)), np.full(len(high_x), rho)])
    b = np.concatenate([np.zeros(len(low_x)), np.ones(len(high_x))])
    covariance = np.outer(a, a) * _rbf(x, x, low_length, low_variance)
    covariance += np.outer(b, b) * _rbf(x, x, length, variance) + alpha * np.eye(len(x))
    weights = np.linalg.solve(covariance, values)
    _, logdet = np.linalg.slogdet(covariance)
    likelihood = -0.5 * values @ weights - 0.5 * logdet - 0.5 * len(x) * np.log(2 * np.pi) - len(x) * np.log(scale)
    out: dict[str, FloatArray] = {"likelihood": np.asarray([likelihood], dtype=np.float64)}
    for name, factor, correction, centre in [("high", rho, 1.0, high_mean), ("low", 1.0, 0.0, low_mean)]:
        cross = _rbf(queries, x, low_length, low_variance) * (factor * a)
        cross += _rbf(queries, x, length, variance) * (correction * b)
        prior = factor**2 * low_variance + correction**2 * variance
        explained = np.sum(cross * np.linalg.solve(covariance, cross.T).T, axis=1)
        out[name + "Mean"] = np.asarray(cross @ weights * scale + centre, dtype=np.float64)
        out[name + "Std"] = np.asarray(np.sqrt(np.maximum(prior - explained, 0.0)) * scale, dtype=np.float64)
    return out


def cases() -> list[Case]:
    out: list[Case] = []
    for name, seed, d, m, n, theta in [
        ("line", 1, 1, 12, 5, (0.2, 1.3, 0.5, 0.4, 1.7)),
        ("plane", 2, 2, 25, 8, (0.6, 0.9, 1.1, 0.2, -0.8)),
    ]:
        random = rng(seed)
        low_x = np.round(random.uniform(0, 1, size=(m, d)), 4)
        high_x = np.round(random.uniform(0, 1, size=(n, d)), 4)
        low_y = np.round(np.sin(5 * low_x.sum(axis=1)) * 3 + 1, 4)
        high_y = np.round(2 * np.sin(5 * high_x.sum(axis=1)) * 3 + high_x[:, 0] - 4, 4)
        queries = np.round(random.uniform(0, 1, size=(6, d)), 4)
        output = _posterior(low_x, low_y, high_x, high_y, queries, theta, 1e-6)
        inputs = [low_x, low_y, high_x, high_y, queries, np.asarray(theta, dtype=np.float64)]
        out.append(case(name, "fidelity", inputs, output, rtol=1e-7, atol=1e-7, alpha=1e-6))
    return out
