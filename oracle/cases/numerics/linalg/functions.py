"""Matrix functions and matrix equations against scipy.linalg (and sklearn's Johnson-Lindenstrauss bound)."""

import numpy as np
import scipy
import scipy.linalg as sl
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng, spd
from sklearn.random_projection import johnson_lindenstrauss_min_dim

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "scikit-learn": sklearn.__version__}


def cases() -> list[Case]:
    g = rng(29)
    out: list[Case] = []
    for scale in [0.01, 0.5, 3.0, 30.0]:
        a = g.normal(size=(4, 4)) * scale
        out.append(case(f"expm/{scale}", "expm", [a], sl.expm(a), rtol=1e-10, atol=1e-13))
    a, e = g.normal(size=(3, 3)), g.normal(size=(3, 3))
    _, frechet = sl.expm_frechet(a, e)
    out.append(case("expmFrechet", "expmFrechet", [a, e], frechet, rtol=1e-10, atol=1e-13))
    pos = spd(g, 4) / 4 + g.normal(size=(4, 4)) * 0.1  # eigenvalues comfortably in the right half-plane
    out.append(case("sqrtm", "sqrtm", [pos], np.real(sl.sqrtm(pos)), rtol=1e-9, atol=1e-12))
    out.append(case("logm", "logm", [pos], np.real(sl.logm(pos)), rtol=1e-9, atol=1e-12))
    # A general (non-symmetric) matrix with distinct real and complex eigenvalues, for the Schur-Parlett funm.
    general = np.array([[1.0, 2.0, 0.5, 0.0], [-1.5, 0.3, 1.0, 0.2], [0.0, 0.4, -0.7, 1.1], [0.3, 0.0, -0.9, 0.6]])
    for name, fn in [("exp", np.exp), ("sin", np.sin), ("cos", np.cos), ("sqrt", np.sqrt)]:
        shifted = general + 3 * np.eye(4) if name == "sqrt" else general
        value, _ = sl.funm(shifted, fn, disp=False)
        out.append(case(f"funm/{name}", "funm", [shifted], np.real(value), rtol=1e-9, atol=1e-11, fn_name=name))
    m, n = 3, 2
    sa, sb, sq = g.normal(size=(m, m)), g.normal(size=(n, n)), g.normal(size=(m, n))
    out.append(case("solveSylvester", "solveSylvester", [sa, sb, sq], sl.solve_sylvester(sa, sb, sq), rtol=1e-9))
    stable = g.normal(size=(3, 3)) - 3 * np.eye(3)
    q = spd(g, 3)
    out.append(
        case(
            "solveContinuousLyapunov",
            "solveContinuousLyapunov",
            [stable, q],
            sl.solve_continuous_lyapunov(stable, q),
            rtol=1e-9,
        )
    )
    contraction = g.normal(size=(3, 3)) * 0.3
    out.append(
        case(
            "solveDiscreteLyapunov",
            "solveDiscreteLyapunov",
            [contraction, q],
            sl.solve_discrete_lyapunov(contraction, q),
            rtol=1e-9,
        )
    )
    ca, cb = g.normal(size=(3, 3)), g.normal(size=(3, 2))
    cq, cr = spd(g, 3), spd(g, 2)
    out.append(
        case("solveCare", "solveCare", [ca, cb, cq, cr], sl.solve_continuous_are(ca, cb, cq, cr), rtol=1e-8, atol=1e-10)
    )
    out.append(
        case(
            "solveDare",
            "solveDare",
            [ca * 0.5, cb, cq, cr],
            sl.solve_discrete_are(ca * 0.5, cb, cq, cr),
            rtol=1e-8,
            atol=1e-10,
        )
    )
    for points, eps in [(1000, 0.1), (1e6, 0.5), (50, 0.9)]:
        out.append(
            case(
                f"johnsonLindenstraussDim/{points}/{eps}",
                "johnsonLindenstraussDim",
                [],
                np.array(float(johnson_lindenstrauss_min_dim(int(points), eps=eps))),
                n=points,
                eps=eps,
            )
        )
    # Eigenvalues -2, -0.5, 1 and 3 behind a random similarity: well away from the imaginary axis.
    t = g.normal(size=(4, 4)) + 2 * np.eye(4)
    mixed = t @ np.diag([-2.0, -0.5, 1.0, 3.0]) @ np.linalg.inv(t)
    out.append(case("signm", "signm", [mixed], np.real(sl.signm(mixed)), rtol=1e-9, atol=1e-11))
    # Larger matrix equations, whose real Schur forms have 2 x 2 blocks (complex eigenvalues), for the Bartels-Stewart
    # solvers; a separate generator so the cases above keep their draws.
    h = rng(31)
    big_a = h.normal(size=(12, 12)) - 6 * np.eye(12)
    big_b = h.normal(size=(9, 9))
    big_q = h.normal(size=(12, 9))
    out.append(
        case(
            "solveSylvester/12x9",
            "solveSylvester",
            [big_a, big_b, big_q],
            sl.solve_sylvester(big_a, big_b, big_q),
            rtol=1e-8,
            atol=1e-10,
        )
    )
    wide_a = h.normal(size=(7, 7)) - 5 * np.eye(7)
    wide_b = h.normal(size=(15, 15)) + 2 * np.eye(15)
    wide_q = h.normal(size=(7, 15))
    out.append(
        case(
            "solveSylvester/7x15",
            "solveSylvester",
            [wide_a, wide_b, wide_q],
            sl.solve_sylvester(wide_a, wide_b, wide_q),
            rtol=1e-8,
            atol=1e-10,
        )
    )
    big_stable = h.normal(size=(15, 15)) - 6 * np.eye(15)
    big_spd = spd(h, 15)
    out.append(
        case(
            "solveContinuousLyapunov/15",
            "solveContinuousLyapunov",
            [big_stable, big_spd],
            sl.solve_continuous_lyapunov(big_stable, big_spd),
            rtol=1e-8,
            atol=1e-10,
        )
    )
    big_contraction = h.normal(size=(15, 15)) * 0.2
    out.append(
        case(
            "solveDiscreteLyapunov/15",
            "solveDiscreteLyapunov",
            [big_contraction, big_spd],
            sl.solve_discrete_lyapunov(big_contraction, big_spd),
            rtol=1e-8,
            atol=1e-10,
        )
    )
    return out
