"""The prototype classifier against its definition with scipy's pieces: the class means (weighted or not), the squared
Euclidean or cosine distances of `scipy.spatial.distance.cdist` and the softmax of `scipy.special.softmax` over minus
the scaled distances."""

from typing import Literal

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from scipy.spatial.distance import cdist
from scipy.special import softmax

REFERENCE: dict[str, str] = {"scipy": scipy.__version__, "numpy": np.__version__}


def prototypes(x: FloatArray, y: FloatArray, weights: FloatArray) -> FloatArray:
    """The weighted class means, one row per class in sorted order."""
    classes = np.unique(y)
    return np.stack([np.average(x[y == c], axis=0, weights=weights[y == c]) for c in classes])


def cases() -> list[Case]:
    g = rng(2017)
    out: list[Case] = []
    for k in [2, 3]:
        centres = g.normal(scale=3.0, size=(k, 3))
        y = np.repeat(np.arange(k, dtype=np.float64), 8)
        x = centres[y.astype(int)] + g.normal(size=(len(y), 3))
        held = g.normal(scale=3.0, size=(7, 3))
        weights = g.uniform(0.2, 2.0, size=len(y))
        settings: list[tuple[Literal["sqeuclidean", "cosine"], float]] = [
            ("sqeuclidean", 1.0),
            ("sqeuclidean", 0.3),
            ("cosine", 10.0),
        ]
        for metric, scale in settings:
            for weighted in [False, True]:
                w = weights if weighted else np.ones(len(y))
                protos = prototypes(x, y, w)
                logits = -scale * cdist(held, protos, metric=metric)
                proba = softmax(logits, axis=1)
                decision = logits[:, 1] - logits[:, 0] if k == 2 else logits
                out.append(
                    case(
                        f"{k}-classes/{metric}/{scale:g}/{'weighted' if weighted else 'plain'}",
                        "prototype",
                        [x, y, held, weights],
                        {
                            "prototypes": protos,
                            "proba": proba,
                            "decision": decision,
                            "predict": np.argmax(proba, axis=1).astype(np.float64),
                        },
                        rtol=1e-12,
                        atol=1e-12,
                        metric=metric,
                        scale=scale,
                        weighted=weighted,
                    )
                )
    return out
