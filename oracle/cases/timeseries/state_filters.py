"""The particle filter estimator (timeseries/state-filters.ts) against the exact Kalman filter of filterpy.

A constant-velocity model observed in position is linear and Gaussian, so the particle filter's weighted means and its
estimate of the log evidence converge to the Kalman filter's filtered means and log likelihood (filterpy's
`KalmanFilter.batch_filter` and the sum of `log_likelihood`). A cloud of a few thousand particles agrees with them
only to its Monte Carlo error, so the tolerances are a fraction of the filtered standard deviation and a fraction of a
nat, set from the Kalman covariances here; the proposals (bootstrap, auxiliary) and the resampling schemes are all
held to the same reference. The nonlinear Kalman filter estimator needs no case of its own: it is checked against the
filterpy cases of dynamics/filtering/nonlinear."""

import filterpy
import numpy as np
import numpy.typing as npt
from filterpy.kalman import KalmanFilter
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"filterpy": filterpy.__version__, "numpy": np.__version__}

type Matrix = npt.NDArray[np.float64]


def cases() -> list[Case]:
    g = rng(404)
    dt = 0.5
    f_mat = np.array([[1.0, dt], [0.0, 1.0]])
    h_mat = np.array([[1.0, 0.0]])
    q_mat = 0.1 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    r_mat = np.array([[0.5]])
    x0 = np.array([0.0, 1.0])
    p0 = np.diag([1.0, 2.0])
    steps = 20
    state = x0.copy()
    chol = np.linalg.cholesky(q_mat)
    zs = np.zeros((steps, 1))
    for t in range(steps):
        state = f_mat @ state + chol @ g.normal(size=2)
        zs[t] = h_mat @ state + np.sqrt(r_mat[0, 0]) * g.normal()
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.F, kf.H, kf.Q, kf.R, kf.x, kf.P = f_mat, h_mat, q_mat, r_mat, x0.copy(), p0.copy()
    means, covs, _, _ = kf.batch_filter(zs)
    kf2 = KalmanFilter(dim_x=2, dim_z=1)
    kf2.F, kf2.H, kf2.Q, kf2.R, kf2.x, kf2.P = f_mat, h_mat, q_mat, r_mat, x0.copy(), p0.copy()
    loglik = 0.0
    for z in zs:
        kf2.predict()
        kf2.update(z)
        loglik += kf2.log_likelihood
    means_2d: Matrix = np.asarray(means).reshape(steps, 2)
    sd = float(np.sqrt(np.max(np.diagonal(np.asarray(covs), axis1=1, axis2=2))))
    inputs = [zs, f_mat, h_mat, q_mat, r_mat, x0, p0]
    particles = 3000
    out: list[Case] = []
    for proposal, resampling in [
        ("bootstrap", "systematic"),
        ("bootstrap", "multinomial"),
        ("bootstrap", "stratified"),
        ("bootstrap", "residual"),
        ("auxiliary", "systematic"),
    ]:
        label = f"{proposal}/{resampling}"
        settings = {"particles": particles, "proposal": proposal, "resampling": resampling}
        # The weighted means of a cloud of 3000 are within a few hundredths of a filtered sd of the exact ones (the
        # largest gap seen is 0.04 sd); a tenth of a sd is about three times that.
        out.append(case(f"{label}/means", "particleMeans", inputs, means_2d, rtol=0.0, atol=0.1 * sd, **settings))
        # The log evidence estimate is within 0.2 nat of the exact one over twenty steps; half a nat allows for it.
        out.append(
            case(
                f"{label}/logEvidence",
                "particleLogEvidence",
                inputs,
                np.asarray(loglik),
                rtol=0.0,
                atol=0.5,
                **settings,
            )
        )
    return out
