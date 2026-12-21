"""Soft-sharing multi-task ridge (Evgeniou and Pontil 2004) against scikit-learn's Ridge on the stacked design: with
w_t = w_0 + v_t, the objective 1/2 sum_t |y_t - X_t w_t|^2 + lambdaTask/2 sum_t |v_t|^2 + lambdaShared/2 |w_0|^2 is a
ridge regression with alpha 1 on the columns [X / sqrt(lambdaShared), blockdiag(X_t) / sqrt(lambdaTask)], whose
coefficients divided by the same square roots are w_0 and the v_t. Each task's intercept is unpenalised, so every task
is centred first and its intercept is its mean target less its mean row times its coefficients."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.linear_model import Ridge

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def solve(
    x: FloatArray, y: FloatArray, task: FloatArray, lam_task: float, lam_shared: float, intercept: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The shared coefficients, the deviations [T, d] and the intercepts [T], tasks in increasing order."""
    tasks = np.unique(task)
    n, d = x.shape
    xc = x.copy()
    yc = y.copy()
    x_means = np.zeros((len(tasks), d))
    y_means = np.zeros(len(tasks))
    if intercept:
        for k, t in enumerate(tasks):
            rows = task == t
            x_means[k] = x[rows].mean(axis=0)
            y_means[k] = y[rows].mean()
            xc[rows] -= x_means[k]
            yc[rows] -= y_means[k]
    blocks = np.zeros((n, len(tasks) * d))
    for k, t in enumerate(tasks):
        rows = task == t
        blocks[rows, k * d : (k + 1) * d] = xc[rows]
    design = np.hstack([xc / np.sqrt(lam_shared), blocks / np.sqrt(lam_task)])
    beta = np.asarray(Ridge(alpha=1.0, fit_intercept=False, solver="cholesky").fit(design, yc).coef_, dtype=np.float64)
    shared = beta[:d] / np.sqrt(lam_shared)
    deviations = beta[d:].reshape(len(tasks), d) / np.sqrt(lam_task)
    coef = shared + deviations
    intercepts = y_means - np.sum(x_means * coef, axis=1) if intercept else np.zeros(len(tasks))
    return shared, deviations, intercepts


def cases() -> list[Case]:
    g = rng(2004)
    d = 3
    sizes = [12, 20, 8, 15]
    shared = np.array([1.0, -2.0, 0.5])
    xs: list[FloatArray] = []
    ys: list[FloatArray] = []
    ts: list[FloatArray] = []
    for k, m in enumerate(sizes):
        xk = g.normal(size=(m, d))
        wk = shared + 0.4 * g.normal(size=d)
        xs.append(xk)
        ys.append(float(k) + xk @ wk + 0.3 * g.normal(size=m))
        ts.append(np.full(m, float(k)))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    task = np.concatenate(ts)
    out: list[Case] = []
    for lam_task, lam_shared, intercept in [(1.0, 1.0, True), (10.0, 0.1, True), (0.05, 5.0, True), (2.0, 0.5, False)]:
        w0, v, b = solve(x, y, task, lam_task, lam_shared, intercept)
        out.append(
            case(
                f"mtr/{lam_task}-{lam_shared}-{'intercept' if intercept else 'none'}",
                "mtr",
                [x, y, task],
                {"shared": w0, "deviations": v, "coef": w0 + v, "intercepts": b},
                rtol=1e-10,
                atol=1e-12,
                lambdaTask=lam_task,
                lambdaShared=lam_shared,
                fitIntercept=intercept,
            )
        )
    return out
