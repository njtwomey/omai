"""The alignment error rate of link sets against nltk (`nltk.translate.metrics.alignment_error_rate`)."""

from importlib.metadata import version

from nltk.translate.metrics import alignment_error_rate
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"nltk": version("nltk")}


def cases() -> list[Case]:
    sure = {(0, 0), (1, 1), (2, 2), (3, 3)}
    possible = sure | {(3, 2), (4, 3)}
    out: list[Case] = []
    for name, predicted in [
        ("exact", sure),
        ("some-possible", {(0, 0), (1, 2), (3, 2), (4, 3)}),
        ("none", set[tuple[int, int]]()),
    ]:
        out.append(
            case(
                name,
                "aer",
                [sorted(predicted), sorted(sure), sorted(possible)],
                [
                    float(alignment_error_rate(sure, predicted)),
                    float(alignment_error_rate(sure, predicted, possible)),
                ],
            )
        )
    return out
