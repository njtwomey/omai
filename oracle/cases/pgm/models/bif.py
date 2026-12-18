"""BIF files against pgmpy: texts written by pgmpy's BIFWriter for the example networks (and one with four states,
three parents and awkward state names), and a hand-written text in the flat `table` form, each read back with pgmpy's
BIFReader; the reference is the joint distribution of what pgmpy read, over the variables in name order. The Asia,
student and sprinkler textbook networks are compared with the same joints built from the oracle's own tables."""

from typing import cast

import numpy as np
import pgmpy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray
from omai_oracle.pgm import NETWORKS, NodeSpec, pgmpy_model
from pgmpy.factors.discrete import DiscreteFactor, TabularCPD
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.readwrite import BIFReader, BIFWriter

REFERENCE: dict[str, str] = {"pgmpy": pgmpy.__version__}

MIXED: list[NodeSpec] = [
    ("Age", ["0_to_3", "4_to_10", "11_plus"], [], [[0.2, 0.5, 0.3]]),
    ("Smoker", ["no", "yes"], [], [[0.75, 0.25]]),
    ("Zone", ["a", "b"], [], [[0.4, 0.6]]),
    (
        "Grade",
        ["lo", "mid", "hi", "top"],
        ["Age", "Smoker", "Zone"],
        [[(i + 1) / 40, (i + 3) / 40, 0.3, 1 - 0.3 - (2 * i + 4) / 40] for i in range(12)],
    ),
]

FLAT = """// A network in the flat table form: the node's own states vary slowest.
network flat {
}
variable rain {
  type discrete [ 2 ] { no, yes };
  property position = (10, 20) ;
}
variable tap {
  type discrete [ 3 ] { off, low, high };
}
variable grass {
  type discrete [ 2 ] { dry, wet };
}
probability ( rain ) {
  table 0.8, 0.2;
}
probability ( tap ) {
  table 0.5, 0.3, 0.2;
}
probability ( grass | rain, tap ) {
  table 0.99, 0.6, 0.2, 0.15, 0.1, 0.05, 0.01, 0.4, 0.8, 0.85, 0.9, 0.95;
}
"""


def joint(model: DiscreteBayesianNetwork) -> FloatArray:
    """The joint probabilities, variables in name order and states in the model's order."""
    factors = [cpd.to_factor() for cpd in cast("list[TabularCPD]", model.get_cpds())]
    product: DiscreteFactor = factors[0].copy()
    for f in factors[1:]:
        product.product(f, inplace=True)
    names = sorted(str(v) for v in product.variables)
    order = [list(product.variables).index(n) for n in names]
    return np.asarray(product.values, dtype=np.float64).transpose(order).reshape(-1)


def read(label: str, text: str) -> Case:
    model = BIFReader(string=text).get_model()
    assert isinstance(model, DiscreteBayesianNetwork)
    return case(label, "joint", [], joint(model), rtol=1e-12, atol=1e-14, text=text)


def textbook(label: str, spec: list[NodeSpec]) -> Case:
    """The joint of one of the library's textbook networks, with the state order it is listed in here."""
    states = {name: s for name, s, _, _ in spec}
    return case(
        f"textbook/{label}",
        "textbook",
        [],
        joint(pgmpy_model(spec)),
        rtol=1e-12,
        atol=1e-14,
        network=label,
        states=states,
    )


def cases() -> list[Case]:
    written = {**NETWORKS, "mixed": MIXED}
    out = [read(f"written/{label}", str(BIFWriter(pgmpy_model(spec)))) for label, spec in written.items()]
    out.append(read("flat", FLAT))
    out.extend(textbook(label, spec) for label, spec in NETWORKS.items())
    return out
