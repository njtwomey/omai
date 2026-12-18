"""IBM Models 1 and 2 against nltk.

`IBMModel1` starts from a uniform table and runs EM; `IBMModel2` first runs Model 1 for twice as many iterations, then
EM over the table and the positions `d(i | j, l, m)`. In nltk's terms the corpus is `AlignedSent(target, source)`: the
model is of the target words given the source words. nltk normalises a target word's posterior over every occurrence of
that word in the sentence, so no sentence here repeats a word (then it is the textbook model). The cases keep the table
entries of every pair of words that share a sentence, the positions and the alignments after each number of iterations
(a tie goes to the last source position, NULL wins only alone)."""

from importlib.metadata import version

from nltk.translate import AlignedSent, IBMModel1, IBMModel2
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"nltk": version("nltk")}

CORPUS: list[tuple[list[str], list[str]]] = [
    (["the", "house"], ["das", "haus"]),
    (["the", "book"], ["das", "buch"]),
    (["a", "book"], ["ein", "buch"]),
    (["the", "small", "house"], ["das", "kleine", "haus"]),
    (["a", "small", "book"], ["ein", "kleines", "buch"]),
    (["the", "house", "is", "small"], ["das", "haus", "ist", "klein"]),
    (["the", "book", "is", "old"], ["das", "buch", "ist", "alt"]),
    (["he", "reads", "the", "book"], ["er", "liest", "das", "buch"]),
    (["he", "buys", "a", "house"], ["er", "kauft", "ein", "haus"]),
    (["she", "reads", "a", "small", "book"], ["sie", "liest", "ein", "kleines", "buch"]),
    (["the", "old", "house"], ["das", "alte", "haus"]),
    (["she", "does", "not", "read"], ["sie", "liest", "nicht"]),
    (["he", "buys", "the", "old", "book"], ["er", "kauft", "das", "alte", "buch"]),
    (["look"], ["schau", "doch", "mal"]),
]


def aligned() -> list[AlignedSent]:
    """The corpus as nltk takes it: target words, then source words."""
    return [AlignedSent(list(target), list(source)) for source, target in CORPUS]


def table(model: IBMModel1 | IBMModel2) -> list[list[str | float]]:
    """Every pair of words that share a sentence, NULL written as the empty string, with its probability."""
    pairs: dict[tuple[str, str], float] = {}
    for source, target in CORPUS:
        for t in target:
            for s in [None, *source]:
                pairs[("" if s is None else s, t)] = float(model.translation_table[t][s])
    return [[s, t, p] for (s, t), p in sorted(pairs.items())]


def links(sentences: list[AlignedSent]) -> list[list[int | None]]:
    """The source position of each target word, None for NULL."""
    out: list[list[int | None]] = []
    for sentence in sentences:
        by_target: dict[int, int | None] = {j: i for j, i in sentence.alignment}
        out.append([by_target[j] for j in range(len(sentence.words))])
    return out


def positions(model: IBMModel2) -> dict[str, list[list[float]]]:
    """For each pair of lengths, d(i | j, l, m) as rows over the target positions."""
    out: dict[str, list[list[float]]] = {}
    for source, target in CORPUS:
        length, width = len(source), len(target)
        out[f"{length},{width}"] = [
            [float(model.alignment_table[i][j][length][width]) for i in range(length + 1)] for j in range(1, width + 1)
        ]
    return out


def cases() -> list[Case]:
    sentences: list[list[list[str]]] = [[source, target] for source, target in CORPUS]
    out: list[Case] = []
    for iterations in [1, 2, 3, 5, 10]:
        corpus = aligned()
        model = IBMModel1(corpus, iterations)
        out.append(
            case(
                f"ibm1/{iterations}",
                "ibm1",
                [sentences],
                {"table": table(model), "alignments": links(corpus)},
                rtol=1e-9,
                atol=1e-12,
                iterations=iterations,
            )
        )
    for iterations in [1, 3, 5]:
        corpus = aligned()
        second = IBMModel2(corpus, iterations)
        out.append(
            case(
                f"ibm2/{iterations}",
                "ibm2",
                [sentences],
                {"table": table(second), "alignments": links(corpus), "positions": positions(second)},
                rtol=1e-9,
                atol=1e-12,
                iterations=iterations,
            )
        )
    return out
