"""The principal-component detector (anomaly/pca-detector.ts) against scikit-learn's PCA and scipy's distributions.

The detector's statistics are those of multivariate statistical process control: the squared prediction error Q (the
squared norm of the residual after projecting the centred row on the kept axes) and Hotelling's T-squared (the squared
scores over the variances of the kept axes), with the control limits of Jackson and Mudholkar (1979) for Q and the
F-distribution limit k (n^2 - 1) / (n (n - k)) F(k, n - k) for T-squared. pyod's `PCA` detector is a different score
(the Mahalanobis-type sum over components) and is not installed; here the axes, the variances, the projections and the
reconstruction are scikit-learn's `PCA` (full SVD, variances with n - 1), the limits are written out with scipy's
normal and F quantiles, and a fractional number of components follows scikit-learn's rule. The sign of an axis is
arbitrary, so the axes are compared by absolute value. The threshold is the (1 - contamination) quantile of the
training scores or, with control limits, the limit of the statistic ('both' scores the larger of Q and T-squared over
their limits, flagged at 1)."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng
from scipy.stats import f as f_distribution
from scipy.stats import norm
from sklearn import __version__ as sklearn_version
from sklearn.decomposition import PCA

REFERENCE: dict[str, str] = {"scikit-learn": sklearn_version, "numpy": np.__version__}

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]

TOL = {"rtol": 1e-9, "atol": 1e-10}


def jackson_mudholkar(residual_variances: Vector, confidence: float) -> float:
    theta = [float(np.sum(residual_variances**i)) for i in (1, 2, 3)]
    if not theta[0] > 0:
        return 0.0
    h0 = 1 - 2 * theta[0] * theta[2] / (3 * theta[1] ** 2)
    c = float(norm.ppf(confidence))
    inner = c * np.sqrt(2 * theta[1] * h0 * h0) / theta[0] + 1 + theta[1] * h0 * (h0 - 1) / theta[0] ** 2
    return float(theta[0] * max(inner, 0.0) ** (1 / h0))


def hotelling(k: int, n: int, confidence: float) -> float:
    return float(k * (n * n - 1) / (n * (n - k)) * f_distribution.ppf(confidence, k, n - k))


def statistics(rows: Matrix, centre: Vector, axes: Matrix, variances: Vector) -> tuple[Vector, Vector, Matrix, Matrix]:
    """Q, T-squared, the squared residual of each feature and the reconstruction of each row."""
    centred = rows - centre
    scores = centred @ axes.T
    residual = centred - scores @ axes
    return np.sum(residual**2, axis=1), np.sum(scores**2 / variances, axis=1), residual**2, scores @ axes + centre


def combined(q_stat: Vector, t2_stat: Vector, statistic: str, limit_q: float, limit_t2: float) -> Vector:
    """The score of each row: Q, T-squared, or the larger of the two over their limits."""
    if statistic == "q":
        return q_stat
    if statistic == "t2":
        return t2_stat
    return np.maximum(q_stat / max(limit_q, 1e-300), t2_stat / limit_t2)


def cases() -> list[Case]:
    g = rng(1979)
    n, d = 80, 5
    latent = g.normal(size=(n, 2)) * np.array([3.0, 1.5])
    x = latent @ g.normal(size=(2, d)) + 0.25 * g.normal(size=(n, d)) + np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    q = x[:6] + np.array(
        [
            [0, 0, 0, 0, 0],
            [2.5, 0, 0, 0, 0],
            [0, 0, 0, 0, -3.0],
            [0, 1.5, -1.5, 0, 0],
            [8.0, 8.0, 8.0, 8.0, 8.0],
            [0, 0, 0, 0, 0],
        ]
    )
    q[5] = x.mean(axis=0) + 4.0 * (x[0] - x.mean(axis=0))
    full = PCA(svd_solver="full").fit(x)
    out: list[Case] = []
    settings = [
        ("k2/q/contamination", 2, "q", "contamination"),
        ("k2/t2/contamination", 2, "t2", "contamination"),
        ("k2/both/limit", 2, "both", "control-limit"),
        ("k3/t2/limit", 3, "t2", "control-limit"),
        ("fraction0.9/q/limit", 0.9, "q", "control-limit"),
    ]
    for name, components, statistic, rule in settings:
        if components < 1:
            ratio = np.cumsum(full.explained_variance_ratio_)
            k = int(np.searchsorted(ratio, components, side="right")) + 1
        else:
            k = int(components)
        pca = PCA(n_components=k, svd_solver="full").fit(x)
        variances = np.asarray(full.explained_variance_[:k])
        rest = np.asarray(full.explained_variance_[k:])
        limit_q = jackson_mudholkar(rest, 0.99)
        limit_t2 = hotelling(k, n, 0.99)

        centre = np.asarray(pca.mean_, dtype=np.float64)
        axes = np.asarray(pca.components_, dtype=np.float64)
        q_train, t2_train = statistics(x, centre, axes, variances)[:2]
        q_stat, t2_stat, contributions, reconstruction = statistics(q, centre, axes, variances)

        if rule == "control-limit":
            threshold = {"q": limit_q, "t2": limit_t2, "both": 1.0}[statistic]
        else:
            threshold = float(np.quantile(combined(q_train, t2_train, statistic, limit_q, limit_t2), 0.9))
        scores = combined(q_stat, t2_stat, statistic, limit_q, limit_t2)
        out.append(
            case(
                f"pca-detector/{name}",
                "pcaDetector",
                [x, q],
                {
                    "components": np.abs(axes),
                    "variances": variances,
                    "residualVariances": rest,
                    "limitQ": np.asarray(limit_q),
                    "limitT2": np.asarray(limit_t2),
                    "q": q_stat,
                    "t2": t2_stat,
                    "contributions": contributions,
                    "reconstruct": reconstruction,
                    "scores": scores,
                    "decision": threshold - scores,
                    "predict": np.where(scores > threshold, -1.0, 1.0),
                    "threshold": np.asarray(threshold),
                },
                **TOL,
                nComponents=components,
                statistic=statistic,
                rule=rule,
                contamination=0.1,
                confidence=0.99,
            )
        )
    return out
