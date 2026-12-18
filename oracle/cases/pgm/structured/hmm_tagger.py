"""The counting HMM tagger and its baseline against nltk.

`HiddenMarkovModelTrainer.train_supervised` with a Lidstone estimator counts starts, transitions and emissions and
smooths them by adding gamma, with one bin per tag for starts and transitions and one per word of the training data for
emissions; a word it has not seen has the probability of a zero count. The cases keep its Viterbi paths, the log
probability of each test sentence and the probability of each tag at each word (forward times backward). The baseline
is `UnigramTagger` (each word its most frequent tag, ties broken by the tag first seen with the word) backing off to
`DefaultTagger` of the most frequent tag."""

from collections import Counter
from importlib.metadata import version

import numpy as np
import numpy.typing as npt
from nltk.probability import FreqDist, LidstoneProbDist
from nltk.tag import DefaultTagger, UnigramTagger, hmm
from omai_oracle.fixture import Case, case

REFERENCE: dict[str, str] = {"nltk": version("nltk")}

# Small on purpose: ambiguous words (can, saw, run, fish, watch, book), a tag that only ends sentences, unseen words.
TRAIN: list[list[tuple[str, str]]] = [
    [("we", "PRON"), ("can", "AUX"), ("fish", "VERB"), (".", "PUNCT")],
    [("the", "DET"), ("can", "NOUN"), ("is", "AUX"), ("old", "ADJ"), (".", "PUNCT")],
    [("I", "PRON"), ("saw", "VERB"), ("the", "DET"), ("fish", "NOUN"), (".", "PUNCT")],
    [("the", "DET"), ("saw", "NOUN"), ("can", "AUX"), ("cut", "VERB"), ("wood", "NOUN")],
    [("they", "PRON"), ("run", "VERB"), ("a", "DET"), ("run", "NOUN"), (".", "PUNCT")],
    [("watch", "VERB"), ("the", "DET"), ("old", "ADJ"), ("watch", "NOUN"), ("!", "PUNCT")],
    [("book", "VERB"), ("a", "DET"), ("book", "NOUN")],
    [("fish", "NOUN"), ("swim", "VERB"), ("and", "CONJ"), ("run", "VERB"), (".", "PUNCT")],
    [("old", "ADJ"), ("men", "NOUN"), ("fish", "VERB"), ("and", "CONJ"), ("watch", "VERB")],
    # "light": a verb once, then an adjective and a noun twice each, so the baseline has a tie to settle.
    [("light", "VERB"), ("a", "DET"), ("light", "ADJ"), ("light", "NOUN")],
    [("light", "ADJ"), ("light", "NOUN")],
]

TEST: list[list[str]] = [
    ["we", "can", "cut", "the", "can", "."],
    ["I", "saw", "a", "saw"],
    ["they", "watch", "the", "fish", "run", "!"],
    ["old", "trout", "swim", "and", "leap", "."],
    ["book", "the", "old", "book"],
    ["fish"],
    ["a", "light", "light"],
]

GAMMAS: list[float] = [0.1, 1.0, 0.01]


def estimator(gamma: float) -> "type[LidstoneProbDist] | object":
    """The estimator nltk calls for each distribution, with the number of bins it chooses."""

    def make(counts: FreqDist, bins: int) -> LidstoneProbDist:
        return LidstoneProbDist(counts, gamma, bins)

    return make


def marginals(tagger: hmm.HiddenMarkovModelTagger, words: list[str]) -> npt.NDArray[np.float64]:
    """Forward times backward, normalised, from nltk's own recursions (which are in base 2)."""
    unlabelled = [(w, None) for w in words]
    forward = tagger._forward_probability(unlabelled)  # pyright: ignore[reportPrivateUsage]
    backward = tagger._backward_probability(unlabelled)  # pyright: ignore[reportPrivateUsage]
    joint = np.exp2(forward + backward)
    out: npt.NDArray[np.float64] = joint / joint.sum(axis=1, keepdims=True)
    return out


def cases() -> list[Case]:
    out: list[Case] = []
    sentences = [[list(pair) for pair in sentence] for sentence in TRAIN]
    for gamma in GAMMAS:
        tagger = hmm.HiddenMarkovModelTrainer().train_supervised(TRAIN, estimator=estimator(gamma))
        states: list[str] = list(tagger._states)  # pyright: ignore[reportPrivateUsage]
        out.append(
            case(
                f"hmm/gamma={gamma}",
                "hmm",
                [sentences, TEST],
                {
                    "tags": states,
                    "paths": [[tag for _, tag in tagger.tag(words)] for words in TEST],
                    "logLikelihood": np.array(
                        [float(tagger.log_probability([(w, None) for w in words])) * np.log(2) for words in TEST]
                    ),
                    "marginals": np.concatenate([marginals(tagger, words) for words in TEST]),
                },
                rtol=1e-10,
                atol=1e-12,
                alpha=gamma,
            )
        )
    most_frequent = Counter(tag for sentence in TRAIN for _, tag in sentence).most_common(1)[0][0]
    baseline = UnigramTagger(TRAIN, backoff=DefaultTagger(most_frequent))
    out.append(
        case(
            "unigram",
            "unigram",
            [sentences, TEST],
            {"paths": [[tag for _, tag in baseline.tag(words)] for words in TEST]},
        )
    )
    return out
