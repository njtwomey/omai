"""The readout of an echo state network (Jaeger 2001) against scikit-learn's `Ridge`: the reservoir states of the leaky
update `x' = (1 - a) x + a tanh(s W_in [b, u] + W x)` from zero, restated in numpy over given weights, the features
`[1, u, x]` after the washout, and `Ridge(fit_intercept=False)` on them; the teacher-forced predictions of a held
sequence follow."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.linear_model import Ridge

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}


def states(u: FloatArray, w: FloatArray, win: FloatArray, leak: float, scale: float, bias: float) -> FloatArray:
    """The reservoir state after each input, from the zero state."""
    x = np.zeros(w.shape[0])
    out = np.zeros((len(u), w.shape[0]))
    for t in range(len(u)):
        drive = scale * (win @ np.concatenate([[bias], u[t]]))
        x = (1.0 - leak) * x + leak * np.tanh(drive + w @ x)
        out[t] = x
    return out


def features(u: FloatArray, x: FloatArray) -> FloatArray:
    """The readout's features [1, u, x]."""
    return np.concatenate([np.ones((len(u), 1)), u, x], axis=1)


def cases() -> list[Case]:
    g = rng(2001)
    out: list[Case] = []
    units = 8
    for outputs, inputs, leak, scale, bias, washout, ridge in [
        (1, 1, 1.0, 1.0, 1.0, 5, 1e-3),
        (2, 2, 0.4, 0.7, 0.5, 3, 1e-1),
    ]:
        w = g.normal(size=(units, units))
        w *= 0.9 / np.max(np.abs(np.linalg.eigvals(w)))
        win = g.uniform(-1.0, 1.0, size=(units, 1 + inputs))
        t = np.arange(60, dtype=np.float64)
        u = np.stack([np.sin(0.3 * t + c) for c in range(inputs)], axis=1)
        y = np.stack([np.cos(0.3 * t + 0.5 * c) for c in range(outputs)], axis=1)
        held = np.stack([np.sin(0.25 * t[:20] + c + 0.1) for c in range(inputs)], axis=1)
        z = features(u, states(u, w, win, leak, scale, bias))[washout:]
        readout = Ridge(alpha=ridge, fit_intercept=False, solver="cholesky").fit(z, y[washout:])
        weights = np.asarray(readout.coef_, dtype=np.float64).reshape(outputs, -1).T
        predicted = features(held, states(held, w, win, leak, scale, bias)) @ weights
        out.append(
            case(
                f"readout/{outputs}x{inputs}/{leak:g}",
                "readout",
                [u, y, held, w, win],
                {"weights": weights, "predict": predicted[:, 0] if outputs == 1 else predicted},
                rtol=1e-9,
                atol=1e-10,
                leak=leak,
                scale=scale,
                bias=bias,
                washout=washout,
                ridge=ridge,
            )
        )
    return out
