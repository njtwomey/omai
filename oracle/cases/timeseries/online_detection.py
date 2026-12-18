"""The CUSUM and Page-Hinkley detectors (timeseries/online-detection.ts) against recursions written out in numpy.

No installed library has either: river's `PageHinkley` is not installed and statsmodels has no CUSUM chart (its
`breaks_cusumolsresid` is a different, regression-residual test). So the references are the published recursions,
written here from the formulas and not from the library's code: Page's two-sided tabular CUSUM with a reference value
k and a decision interval h in standard deviations (Montgomery, Introduction to Statistical Quality Control, section
9.1), and the Page-Hinkley test with a tolerance delta, a forgetting factor alpha and a threshold lambda (Page 1954;
Gama et al. 2014), whose running mean comes from a cumulative sum and not from an incremental update. Each case
compares, at every step, the two statistics (after any reset), whether the step raised an alarm and its direction (+1
up, -1 down)."""

import numpy as np
import numpy.typing as npt
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"numpy": np.__version__}

type Vector = npt.NDArray[np.float64]


def stream(g: np.random.Generator) -> Vector:
    """Three regimes of 70 steps: mean 0, then 1.5, then back to -1, with noise standard deviation 0.5."""
    return np.concatenate([g.normal(0.0, 0.5, 70), g.normal(1.5, 0.5, 70), g.normal(-1.0, 0.5, 70)])


def cusum_run(
    x: Vector, target: float | None, sigma: float | None, k: float, h: float, warmup: int, reset: bool
) -> npt.NDArray[np.float64]:
    """Page's tabular CUSUM: the upper and lower sums after each step, the alarm flag and its direction."""
    out = np.zeros((len(x), 4))
    if target is None or sigma is None:
        head = x[:warmup]
        centre = float(head.mean()) if target is None else target
        scale = float(head.std(ddof=1)) if sigma is None else sigma
        start = warmup
    else:
        centre, scale, start = target, sigma, 0
    high = low = 0.0
    for t in range(start, len(x)):
        z = (x[t] - centre) / scale
        high = max(0.0, high + z - k)
        low = max(0.0, low - z - k)
        if high > h or low > h:
            out[t, 2] = 1.0
            out[t, 3] = 1.0 if high > h else -1.0
            if reset:
                high = low = 0.0
        out[t, 0], out[t, 1] = high, low
    return out


def page_hinkley_run(
    x: Vector, delta: float, lam: float, alpha: float, min_instances: int, direction: str, reset: bool
) -> npt.NDArray[np.float64]:
    """Page-Hinkley: the up and down statistics (sum minus its running minimum) after each step, alarm and direction."""
    out = np.zeros((len(x), 4))
    seen: list[float] = []
    up = down = up_min = down_min = 0.0
    for t, v in enumerate(x):
        seen.append(float(v))
        mean = float(np.cumsum(seen)[-1] / len(seen))
        up = alpha * up + (v - mean - delta)
        down = alpha * down + (mean - v - delta)
        up_min, down_min = min(up_min, up), min(down_min, down)
        rise = direction != "down" and len(seen) >= min_instances and up - up_min > lam
        fall = direction != "up" and len(seen) >= min_instances and down - down_min > lam
        if rise or fall:
            out[t, 2] = 1.0
            out[t, 3] = 1.0 if rise else -1.0
            if reset:
                seen = []
                up = down = up_min = down_min = 0.0
                continue
        out[t, 0], out[t, 1] = up - up_min, down - down_min
    return out


def cases() -> list[Case]:
    g = rng(77)
    x = stream(g)
    out: list[Case] = []
    for name, target, sigma, k, h, reset in [
        ("known", 0.0, 0.5, 0.5, 5.0, True),
        ("known/no-reset", 0.0, 0.5, 0.25, 4.0, False),
        ("warmup", None, None, 0.5, 5.0, True),
        ("warmup/wide", None, None, 1.0, 8.0, True),
    ]:
        run = cusum_run(x, target, sigma, k, h, 20, reset)
        params = {"allowance": k, "threshold": h, "warmup": 20, "reset": reset}
        if target is not None:
            params |= {"target": target, "sigma": sigma}
        out.append(case(f"cusum/{name}", "cusum", [x], run, rtol=1e-9, atol=1e-9, **params))
    for name, delta, lam, alpha, direction, reset in [
        ("both", 0.005, 8.0, 1.0, "both", True),
        ("up", 0.005, 8.0, 1.0, "up", True),
        ("down", 0.05, 6.0, 1.0, "down", True),
        ("forgetting", 0.005, 6.0, 0.99, "both", True),
        ("no-reset", 0.005, 8.0, 1.0, "both", False),
    ]:
        run = page_hinkley_run(x, delta, lam, alpha, 30, direction, reset)
        params = {
            "delta": delta,
            "threshold": lam,
            "alpha": alpha,
            "minInstances": 30,
            "direction": direction,
            "reset": reset,
        }
        out.append(case(f"page-hinkley/{name}", "pageHinkley", [x], run, rtol=1e-9, atol=1e-9, **params))
    return out
