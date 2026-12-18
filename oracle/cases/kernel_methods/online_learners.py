"""Online kernel learners against scikit-learn's stochastic gradient estimators.

KLMS is stochastic gradient descent on the squared error with a constant step, NORMA the same with weight decay and a
step of eta / sqrt(t) (scikit-learn's `invscaling` with power 0.5), the kernel perceptron and the kernel
passive-aggressive classifier the perceptron and passive-aggressive updates, each without an intercept and with one pass
in the order of the rows per epoch. The linear kernel is scikit-learn's estimator on the raw features. An RBF kernel is
the same estimator on the Nystroem features with every row a landmark: there the feature inner products reproduce the
Gram matrix exactly on the training rows and at every query (a landmark's kernel row is the feature inner product), so
an expansion over the rows and the weight vector in feature space are the same function. Quantised KLMS has no
scikit-learn counterpart and is written out in numpy; kernel recursive least squares is compared with the closed forms
it converges to (ordinary least squares for the linear kernel, interpolation by kernel ridge without a penalty for an
RBF kernel whose dictionary holds every row, kernel ridge on the window for the sliding-window form).
"""

import warnings
from typing import Any

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng, uniform
from sklearn.kernel_approximation import Nystroem
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Perceptron, SGDClassifier, SGDRegressor
from sklearn.metrics.pairwise import rbf_kernel

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__}


def kernel_ridge(alpha: float, gamma: float) -> KernelRidge:
    """`KernelRidge` with an RBF kernel; scikit-learn takes numbers here and its stubs declare other types."""
    params: dict[str, Any] = {"alpha": alpha, "kernel": "rbf", "gamma": gamma}
    return KernelRidge(**params)


def landmark_features(x: FloatArray, xt: FloatArray, gamma: float) -> tuple[FloatArray, FloatArray]:
    """The Nystroem features with every row a landmark, of the rows and of the queries."""
    ny = Nystroem(kernel="rbf", gamma=gamma, n_components=len(x), random_state=0).fit(x)
    return np.asarray(ny.transform(x), dtype=np.float64), np.asarray(ny.transform(xt), dtype=np.float64)


def regression_data(g: np.random.Generator, n: int, d: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    x = uniform(g, (n, d), -1.5, 1.5)
    w = np.linspace(1.0, -1.0, d)
    y = x @ w + 0.1 * g.normal(size=n)
    return x, y, uniform(g, (9, d), -1.5, 1.5)


def classification_data(g: np.random.Generator, n: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Two noisy rings: the classes are not linearly separable, so the RBF kernel has something to do."""
    angle = g.uniform(0.0, 2.0 * np.pi, size=n)
    radius = np.where(np.arange(n) % 2 == 0, 0.8, 2.0) + 0.15 * g.normal(size=n)
    x = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    y = (np.arange(n) % 2).astype(np.float64)
    return x, y, uniform(g, (12, 2), -2.5, 2.5)


def sgd_regressor(eta: float, epochs: int, decay: float | None = None, epsilon: float | None = None) -> SGDRegressor:
    """KLMS (constant step, no decay) or NORMA (`invscaling` step, L2 decay) as scikit-learn's SGDRegressor."""
    common: dict[str, Any] = {
        "fit_intercept": False,
        "max_iter": epochs,
        "tol": None,
        "shuffle": False,
        "eta0": eta,
        "learning_rate": "constant" if decay is None else "invscaling",
        "power_t": 0.5,
        "penalty": None if decay is None else "l2",
        "alpha": 0.0 if decay is None else decay,
        "loss": "squared_error" if epsilon is None else "epsilon_insensitive",
    }
    if epsilon is not None:
        common["epsilon"] = epsilon
    return SGDRegressor(**common)


def perceptron_model() -> Perceptron:
    """The perceptron update on the rows in order, no intercept, three epochs (the stubs type `tol` as a string)."""
    params: dict[str, Any] = {
        "penalty": None,
        "alpha": 0.0,
        "fit_intercept": False,
        "max_iter": 3,
        "tol": None,
        "shuffle": False,
        "eta0": 1.0,
    }
    return Perceptron(**params)


def passive_aggressive_model(rate: str, c_value: float) -> SGDClassifier:
    """The passive-aggressive update (`pa1` or `pa2`, `eta0` is C) on the rows in order, no intercept, two epochs."""
    params: dict[str, Any] = {
        "loss": "hinge",
        "penalty": None,
        "learning_rate": rate,
        "eta0": c_value,
        "fit_intercept": False,
        "max_iter": 2,
        "tol": None,
        "shuffle": False,
    }
    return SGDClassifier(**params)


def run_regressor(
    name: str,
    fn: str,
    model: SGDRegressor,
    x: FloatArray,
    y: FloatArray,
    xt: FloatArray,
    gamma: float | None,
    rtol: float,
    atol: float,
    **params: object,
) -> Case:
    """Fit on the raw rows (linear kernel) or on the landmark features (RBF), and record the predictions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if gamma is None:
            model.fit(x, y)
            fitted, predicted = model.predict(x), model.predict(xt)
        else:
            z, zt = landmark_features(x, xt, gamma)
            model.fit(z, y)
            fitted, predicted = model.predict(z), model.predict(zt)
    kernel = "linear" if gamma is None else "rbf"
    return case(
        name,
        fn,
        [x, y, xt],
        {"fitted": np.asarray(fitted, dtype=np.float64), "predict": np.asarray(predicted, dtype=np.float64)},
        rtol=rtol,
        atol=atol,
        kernel=kernel,
        gamma=1.0 if gamma is None else gamma,
        **params,
    )


def quantised_klms(
    x: FloatArray, y: FloatArray, xt: FloatArray, gamma: float, eta: float, radius: float
) -> tuple[FloatArray, FloatArray, int]:
    """Quantised KLMS written out: an input within the radius of a centre adds to the nearest centre's coefficient."""
    centres: list[FloatArray] = []
    coef: list[float] = []

    def predict(q: FloatArray) -> float:
        if not centres:
            return 0.0
        return float(rbf_kernel(np.asarray(centres), q.reshape(1, -1), gamma=gamma)[:, 0] @ np.asarray(coef))

    for xi, yi in zip(x, y, strict=True):
        error = float(yi) - predict(xi)
        if centres:
            distance = np.linalg.norm(np.asarray(centres) - xi, axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] <= radius:
                coef[nearest] += eta * error
                continue
        centres.append(xi)
        coef.append(eta * error)
    c = np.asarray(centres)
    a = np.asarray(coef)
    return rbf_kernel(x, c, gamma=gamma) @ a, rbf_kernel(xt, c, gamma=gamma) @ a, len(centres)


def classifier_case(
    name: str,
    fn: str,
    model: Perceptron | SGDClassifier,
    x: FloatArray,
    y: FloatArray,
    xt: FloatArray,
    gamma: float | None,
    **params: object,
) -> Case:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if gamma is None:
            model.fit(x, y)
            decision = model.decision_function(xt)
        else:
            z, zt = landmark_features(x, xt, gamma)
            model.fit(z, y)
            decision = model.decision_function(zt)
    decision = np.asarray(decision, dtype=np.float64)
    return case(
        name,
        fn,
        [x, y, xt],
        {"decision": decision, "predict": (decision > 0).astype(np.float64)},
        rtol=1e-8 if gamma is None else 1e-6,
        atol=1e-9 if gamma is None else 1e-7,
        kernel="linear" if gamma is None else "rbf",
        gamma=1.0 if gamma is None else gamma,
        **params,
    )


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(2024)

    # KLMS: constant-step SGD on the squared error, in the order of the rows.
    x, y, xt = regression_data(g, 30, 3)
    out.append(
        run_regressor("klms/linear", "klms", sgd_regressor(0.1, 2), x, y, xt, None, 1e-8, 1e-9, eta=0.1, epochs=2)
    )
    x2, y2, xt2 = regression_data(g, 24, 2)
    out.append(
        run_regressor("klms/rbf", "klms", sgd_regressor(0.2, 3), x2, y2, xt2, 0.5, 1e-6, 1e-7, eta=0.2, epochs=3)
    )

    # Quantised KLMS has no scikit-learn counterpart; numpy written out, the dictionary size is part of the answer.
    xq = np.repeat(uniform(g, (6, 2), -1.5, 1.5), 5, axis=0) + 0.04 * g.normal(size=(30, 2))
    xq = xq[g.permutation(30)]
    yq = np.sin(xq[:, 0]) + 0.5 * xq[:, 1]
    xtq = uniform(g, (9, 2), -1.5, 1.5)
    fitted, predicted, size = quantised_klms(xq, yq, xtq, 0.7, 0.3, 0.25)
    out.append(
        case(
            "qklms/rbf",
            "qklms",
            [xq, yq, xtq],
            {"fitted": fitted, "predict": predicted, "size": np.asarray([size], dtype=np.float64)},
            rtol=1e-10,
            atol=1e-11,
            kernel="rbf",
            gamma=0.7,
            eta=0.3,
            quantisation=0.25,
        )
    )

    # NORMA: invscaling SGD with L2 decay (squared loss) or the epsilon-insensitive loss.
    out.append(
        run_regressor(
            "norma/linear-squared",
            "norma",
            sgd_regressor(0.5, 2, decay=0.01),
            x,
            y,
            xt,
            None,
            1e-8,
            1e-9,
            loss="squared",
            eta=0.5,
            lambda_=0.01,
            epochs=2,
        )
    )
    out.append(
        run_regressor(
            "norma/rbf-squared",
            "norma",
            sgd_regressor(0.4, 2, decay=0.05),
            x2,
            y2,
            xt2,
            0.5,
            1e-6,
            1e-7,
            loss="squared",
            eta=0.4,
            lambda_=0.05,
            epochs=2,
        )
    )
    out.append(
        run_regressor(
            "norma/linear-epsilon",
            "norma",
            sgd_regressor(0.5, 2, decay=0.01, epsilon=0.15),
            x,
            y,
            xt,
            None,
            1e-8,
            1e-9,
            loss="epsilon-insensitive",
            epsilon=0.15,
            eta=0.5,
            lambda_=0.01,
            epochs=2,
        )
    )

    # Kernel perceptron and passive-aggressive: the classifiers of scikit-learn on the rows or the landmark features.
    xc, yc, xtc = classification_data(g, 40)
    lin_x = np.column_stack([xc[:, 0] + 2.0 * (yc - 0.5), xc[:, 1]])
    lin_xt = xtc.copy()
    for tag, gamma, a, b, c in [("linear", None, lin_x, yc, lin_xt), ("rbf", 0.6, xc, yc, xtc)]:
        perceptron = perceptron_model()
        out.append(classifier_case(f"perceptron/{tag}", "perceptron", perceptron, a, b, c, gamma, epochs=3))
        # PassiveAggressiveClassifier is deprecated in scikit-learn; its update is this learning rate of the SGD
        # classifier (eta0 is C), and plain PA is PA-I with a cap too large to bind.
        for variant, rate, c_value in [("pa", "pa1", 1e12), ("pa1", "pa1", 0.3), ("pa2", "pa2", 0.3)]:
            pa = passive_aggressive_model(rate, c_value)
            out.append(
                classifier_case(
                    f"passive-aggressive/{tag}-{variant}",
                    "passiveAggressive",
                    pa,
                    a,
                    b,
                    c,
                    gamma,
                    variant=variant,
                    C=c_value,
                    epochs=2,
                )
            )

    # KRLS. The linear kernel with a tiny ALD threshold ends with the ordinary least squares solution.
    xl = uniform(g, (20, 3), -1.5, 1.5)
    yl = xl @ np.asarray([1.0, -2.0, 0.5]) + 0.05 * g.normal(size=20)
    xtl = uniform(g, (8, 3), -1.5, 1.5)
    ols = LinearRegression(fit_intercept=False).fit(xl, yl)
    out.append(
        case(
            "krls/linear-ald",
            "krls",
            [xl, yl, xtl],
            {"predict": ols.predict(xtl), "size": np.asarray([3.0])},
            rtol=1e-7,
            atol=1e-8,
            criterion="ald",
            kernel="linear",
            gamma=1.0,
            aldThreshold=1e-8,
        )
    )
    # An RBF kernel whose dictionary holds every row: the interpolant, kernel ridge with no penalty.
    xr = uniform(g, (10, 2), -2.0, 2.0)
    yr = np.sin(xr[:, 0]) * np.cos(xr[:, 1]) + 0.05 * g.normal(size=10)
    xtr = uniform(g, (9, 2), -2.0, 2.0)
    interpolant = kernel_ridge(1e-12, 0.3).fit(xr, yr)
    out.append(
        case(
            "krls/rbf-ald",
            "krls",
            [xr, yr, xtr],
            {"predict": interpolant.predict(xtr), "size": np.asarray([10.0])},
            rtol=1e-6,
            atol=1e-7,
            criterion="ald",
            kernel="rbf",
            gamma=0.3,
            aldThreshold=1e-6,
        )
    )
    # The sliding window keeps the exact ridge solution on its last observations.
    xs = uniform(g, (25, 2), -2.0, 2.0)
    ys = np.sin(xs[:, 0]) * np.cos(xs[:, 1]) + 0.05 * g.normal(size=25)
    window, ridge = 10, 0.05
    krr = kernel_ridge(ridge, 0.4)
    windowed = krr.fit(xs[-window:], ys[-window:])
    out.append(
        case(
            "krls/sliding-window",
            "krls",
            [xs, ys, xtr],
            {"predict": windowed.predict(xtr), "size": np.asarray([float(window)])},
            rtol=1e-6,
            atol=1e-8,
            criterion="sliding-window",
            kernel="rbf",
            gamma=0.4,
            budget=window,
            regularisation=ridge,
        )
    )
    return out
