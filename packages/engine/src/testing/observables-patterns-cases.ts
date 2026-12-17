/**
 * The table of the observability test of patterns: one row per indexed algorithm. The data are a handful of baskets,
 * sequences and selectors. Not part of the public API: `lib/patterns/observables.test.ts` reads it, with the exemptions
 * beside it.
 */

import * as P from '../lib/patterns/index.ts'
import { type ObservableCase, solverCase } from '../lib/trace/index.ts'

const baskets = [[0, 1, 2], [0, 1], [0, 2], [1, 2], [0, 1, 2, 3], [3], [0, 1], [2, 3]]
const sequences = [
  [[0], [1, 2], [3]],
  [[0, 1], [2], [3]],
  [[0], [3], [1]],
  [[1], [2], [0]],
  [[0], [1], [2], [3]],
]
const selectors = [
  { name: 'a', covers: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] },
  { name: 'b', covers: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0] },
]
const positive = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]

// A miner enumerates every pattern over a support threshold, and a covering search picks one rule at a time: there is
// no objective and no first-order test.
const enumerates = { R3: 'it enumerates the patterns over a support threshold: nothing is optimised' }
const covering = { R3: 'it picks one rule at a time by a local quality measure: nothing is optimised over the set' }

/** The cases of patterns. */
export const cases: readonly ObservableCase[] = [
  solverCase('aprioriAlgorithm', () => P.aprioriAlgorithm(baskets, { minSupport: 0.25 }), {
    steps: 10,
    skip: enumerates,
  }),
  solverCase('fpGrowthAlgorithm', () => P.fpGrowthAlgorithm(baskets, { minSupport: 0.25 }), {
    steps: 100,
    skip: enumerates,
  }),
  solverCase('eclatAlgorithm', () => P.eclatAlgorithm(baskets, { minSupport: 0.25 }), { steps: 100, skip: enumerates }),
  solverCase('prefixSpanAlgorithm', () => P.prefixSpanAlgorithm(sequences, { minSupport: 0.4 }), {
    steps: 200,
    skip: enumerates,
  }),
  solverCase('gspAlgorithm', () => P.gspAlgorithm(sequences, { minSupport: 0.4 }), { steps: 20, skip: enumerates }),
  solverCase('cn2SdAlgorithm', () => P.cn2SdAlgorithm(selectors, positive, { rules: 4 }), {
    steps: 20,
    skip: covering,
  }),
  solverCase('aprioriSdAlgorithm', () => P.aprioriSdAlgorithm(selectors, positive, { rules: 4 }), {
    steps: 20,
    skip: covering,
  }),
]

/** Indexed methods of patterns with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
