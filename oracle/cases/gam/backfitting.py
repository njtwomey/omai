"""Backfitting of an additive model against the joint penalised solution, written out in numpy and scipy.

At fixed smoothing parameters the cycles of backfitting converge to the minimiser of the penalised deviance over all
terms at once. The reference solves that joint problem directly, with no backfitting: the model is the sum of an
intercept and one natural cubic spline per covariate, with knots at evenly spaced quantiles of the distinct values (both
ends included), each spline constrained to sum to zero over the rows. The basis is scipy's natural `CubicSpline`
through the values at the knots, and the penalty is the integrated squared second derivative of the spline, checked
against quadrature of scipy's second derivative. The Gaussian family is one solve of the constrained normal equations;
the Poisson family (local scoring) is penalised iteratively reweighted least squares on them. The cases give the linear
predictor and the penalised deviance.
"""

import numpy as np
import scipy
from cases.gam._spline import deviance, mean_of, roughness, working
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.interpolate import CubicSpline

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}


def knots_of(x: FloatArray, k: int) -> FloatArray:
    """k knots at evenly spaced quantiles of the distinct values, both ends included."""
    unique = np.unique(x)
    inner = np.quantile(unique, np.arange(1, k - 1) / (k - 1))
    return np.asarray([unique[0], *inner, unique[-1]], dtype=np.float64)


def natural_basis(knots: FloatArray, x: FloatArray) -> FloatArray:
    """The natural cubic spline through unit values at each knot, evaluated at x: one column per knot."""
    columns = [np.asarray(CubicSpline(knots, np.eye(len(knots))[j], bc_type="natural")(x)) for j in range(len(knots))]
    return np.stack(columns, axis=1)


def check_penalty(knots: FloatArray, k: FloatArray) -> None:
    """g' K g is the integral of the squared second derivative of the natural spline, by Gauss-Legendre quadrature."""
    values = rng(5).normal(size=len(knots))
    second = CubicSpline(knots, values, bc_type="natural").derivative(2)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    total = 0.0
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        points = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        total += 0.5 * (b - a) * float(np.sum(weights * second(points) ** 2))
    assert abs(total - float(values @ k @ values)) < 1e-9 * (1.0 + total)


def joint_solve(
    weight: FloatArray, z: FloatArray, bases: list[FloatArray], penalties: list[FloatArray], lams: list[float]
) -> tuple[FloatArray, list[FloatArray]]:
    """The constrained penalised weighted least squares of z on an intercept and the spline of each covariate."""
    n = len(z)
    widths = [b.shape[1] for b in bases]
    size = 1 + sum(widths)
    design = np.hstack([np.ones((n, 1)), *bases])
    penalty = np.zeros((size, size))
    constraints = np.zeros((len(bases), size))
    start = 1
    for j, (basis, k, lam) in enumerate(zip(bases, penalties, lams, strict=True)):
        block = slice(start, start + widths[j])
        penalty[block, block] = lam * k
        constraints[j, block] = basis.sum(axis=0)
        start += widths[j]
    normal = design.T @ (weight[:, None] * design) + penalty
    kkt = np.block([[normal, constraints.T], [constraints, np.zeros((len(bases), len(bases)))]])
    rhs = np.concatenate([design.T @ (weight * z), np.zeros(len(bases))])
    solution = np.linalg.solve(kkt, rhs)[:size]
    return solution[:1], list(np.split(solution[1:], np.cumsum(widths)[:-1]))


def additive_fit(
    family: str, y: FloatArray, bases: list[FloatArray], penalties: list[FloatArray], lams: list[float]
) -> tuple[FloatArray, float]:
    """The linear predictor and the penalised deviance of the joint minimiser."""
    n = len(y)

    def predictor(intercept: FloatArray, terms: list[FloatArray]) -> FloatArray:
        return np.asarray(intercept[0] + sum(b @ g for b, g in zip(bases, terms, strict=True)), dtype=np.float64)

    def penalised(intercept: FloatArray, terms: list[FloatArray]) -> float:
        eta = predictor(intercept, terms)
        wiggle = sum(lam * float(g @ k @ g) for g, k, lam in zip(terms, penalties, lams, strict=True))
        fit = np.sum((y - eta) ** 2) if family == "gaussian" else deviance(family, y, mean_of(family, eta))
        return float(fit) + wiggle

    if family == "gaussian":
        intercept, terms = joint_solve(np.ones(n), y, bases, penalties, lams)
        return predictor(intercept, terms), penalised(intercept, terms)
    intercept = np.asarray([np.log(np.mean(y))])
    terms = [np.zeros(b.shape[1]) for b in bases]
    for _ in range(3000):
        weight, z = working(family, y, predictor(intercept, terms))
        new_intercept, new_terms = joint_solve(weight, z, bases, penalties, lams)
        scale = 1.0
        while True:
            trial_intercept = intercept + scale * (new_intercept - intercept)
            trial_terms = [g + scale * (h - g) for g, h in zip(terms, new_terms, strict=True)]
            current = penalised(intercept, terms)
            if penalised(trial_intercept, trial_terms) <= current + 1e-9 * (1.0 + abs(current)) or scale <= 1e-12:
                break
            scale *= 0.5
        before = predictor(intercept, terms)
        intercept, terms = trial_intercept, trial_terms
        if float(np.max(np.abs(predictor(intercept, terms) - before))) < 1e-10:
            break
    else:
        raise AssertionError("penalised IRLS did not converge")
    return predictor(intercept, terms), penalised(intercept, terms)


def cases() -> list[Case]:
    g = rng(808)
    n = 60
    size = 8
    x = g.uniform(0.0, 1.0, (n, 3))
    knots = [knots_of(x[:, j], size) for j in range(3)]
    penalties = [roughness(t) for t in knots]
    for t, k in zip(knots, penalties, strict=True):
        check_penalty(t, k)
    bases = [natural_basis(t, x[:, j]) for j, t in enumerate(knots)]
    out: list[Case] = []

    y = np.sin(4.0 * x[:, 0]) + 0.8 * (x[:, 1] - 0.5) ** 2 + 0.3 * np.cos(6.0 * x[:, 2]) + 0.15 * g.normal(size=n)
    for name, lams in [("smooth", [1e-2, 5e-2, 0.2]), ("flexible", [1e-5, 1e-4, 1e-3])]:
        eta, objective = additive_fit("gaussian", y, bases, penalties, lams)
        out.append(
            case(
                f"gaussian/{name}",
                "backfit",
                [x, y],
                {"eta": eta, "penalisedDeviance": np.asarray([objective])},
                rtol=1e-6,
                atol=1e-8,
                family="gaussian",
                lam0=lams[0],
                lam1=lams[1],
                lam2=lams[2],
            )
        )
    counts = g.poisson(np.exp(0.4 + 0.7 * np.sin(4.0 * x[:, 0]) + 0.5 * x[:, 1] - 0.4 * x[:, 2])).astype(np.float64)
    lams = [1e-2, 5e-2, 0.1]
    eta, objective = additive_fit("poisson", counts, bases, penalties, lams)
    out.append(
        case(
            "poisson/smooth",
            "backfit",
            [x, counts],
            {"eta": eta, "penalisedDeviance": np.asarray([objective])},
            rtol=1e-6,
            atol=1e-8,
            family="poisson",
            lam0=lams[0],
            lam1=lams[1],
            lam2=lams[2],
        )
    )
    return out
