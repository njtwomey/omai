/**
 * The exemptions of the observability test of text: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['topKFuzzyAlgorithm', 0, 0, 0, 1],
    ['indexingAlgorithm', 0, 0, 0, 0],
    ['pcfgEmAlgorithm', 2, 0, 0, 0],
    ['wordAlignmentAlgorithm', 3, 0, 4, 0],
    ['dpAlgorithm', 0, 0, 1, 0],
    ['dpAlgorithm:lcs', 0, 0, 2, 0],
    ['dpAlgorithm:sellers', 0, 0, 1, 0],
    ['fellegiSunterAlgorithm', 2, 0, 0, 0],
    ['ngramTrainingAlgorithm', 1, 0, 0, 0],
    ['bpeTrainingAlgorithm', 0, 0, 0, 1],
    ['bpeTokenizeAlgorithm', 0, 0, 1, 0],
    ['unigramTrainingAlgorithm', 1, 0, 0, 0],
    ['wordPieceAlgorithm', 0, 0, 0, 0],
    ['cykAlgorithm', 0, 0, 0, 0],
    ['earleyAlgorithm', 0, 0, 0, 0],
    ['trainPunktAlgorithm', 0, 0, 0, 0],
    ['topKFuzzy', 0, 0, 0, 1],
    ['trainPcfg', 2, 0, 0, 0],
    ['dpTable', 0, 0, 1, 0],
    ['fellegiSunter', 2, 0, 0, 0],
    ['trainBpe', 0, 0, 0, 1],
    ['bpeTokenize', 0, 0, 1, 0],
    ['trainUnigram', 1, 0, 0, 0],
    ['wordPieceTokenize', 0, 0, 0, 0],
    ['cyk', 0, 0, 0, 0],
    ['earley', 0, 0, 0, 0],
    ['trainPunkt', 0, 0, 0, 0],
  ],
}
