"""The matrix profile detector against stumpy: the profile of a series against itself (`stump`, z-normalised windows,
and `aamp`, raw windows; the default exclusion zone of a quarter window) and the score of each value, the mean
profile of the windows that hold it."""

import numpy as np
import stumpy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"stumpy": stumpy.__version__}


def point_scores(profile: np.ndarray, window: int, n: int) -> np.ndarray:
    """The mean profile of the windows that hold each value."""
    total = np.zeros(n)
    count = np.zeros(n)
    for i, p in enumerate(profile):
        total[i : i + window] += p
        count[i : i + window] += 1
    return total / count


def cases() -> list[Case]:
    g = rng(2016)
    t = np.arange(150, dtype=np.float64)
    x = np.sin(t / 1.6) + 0.1 * g.normal(size=t.size)
    x[90:98] = 0.0
    out: list[Case] = []
    for window in [8, 12]:
        for normalize in [True, False]:
            raw = stumpy.stump(x, window) if normalize else stumpy.aamp(x, window)
            profile = np.asarray(raw[:, 0], dtype=np.float64)
            out.append(
                case(
                    f"profile/{window}/{'shape' if normalize else 'raw'}",
                    "profile",
                    [x],
                    {"profile": profile, "scores": point_scores(profile, window, x.size)},
                    rtol=1e-8,
                    atol=1e-8,
                    window=window,
                    normalize=normalize,
                )
            )
    return out
