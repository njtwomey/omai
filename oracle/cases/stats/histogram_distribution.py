"""A histogram as a distribution, against scipy's rv_histogram in one variable and numpy's histogram2d in two."""

import numpy as np
import scipy
from omai_oracle.fixture import Case, case
from scipy.stats import rv_histogram

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scipy": scipy.__version__}


def cases() -> list[Case]:
    rng = np.random.default_rng(0)
    out: list[Case] = []
    for name, size, bins in [("normal", 60, 7), ("skewed", 40, 5), ("gaps", 8, 12)]:
        x = rng.standard_normal(size) if name != "skewed" else rng.exponential(size=size)
        counts, edges = np.histogram(x, bins=bins)
        reference = rv_histogram((counts, edges), density=False)
        at = np.linspace(edges[0] - 0.5, edges[-1] + 0.5, 23)
        q = np.linspace(0.01, 0.99, 11)
        out.append(
            case(
                f"one/{name}",
                "one",
                [x, at, q],
                {
                    "pdf": np.asarray(reference.pdf(at)),
                    "cdf": np.asarray(reference.cdf(at)),
                    "ppf": np.asarray(reference.ppf(q)),
                    "moments": np.asarray([reference.mean(), reference.var(), reference.entropy()]),
                },
                rtol=1e-10,
                atol=1e-10,
                bins=bins,
            )
        )
    pairs = rng.standard_normal((80, 2))
    density, _, _ = np.histogram2d(pairs[:, 0], pairs[:, 1], bins=4, density=True)
    out.append(case("two/normal", "two", [pairs], {"density": np.asarray(density)}, rtol=1e-12, atol=1e-12, bins=4))
    return out
