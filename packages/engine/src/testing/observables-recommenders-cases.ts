/**
 * The table of the observability test of recommenders: one row per indexed algorithm and estimator, each a small log of who
 * took what that runs in a few milliseconds. Not part of the public API: `lib/recommenders/observables.test.ts` reads it,
 * with the exemptions beside it.
 */

import * as Rec from '../lib/recommenders/index.ts'
import { add, arange, equal, mod, mul, reshape, stack, toFlat, where } from '../lib/tensor/index.ts'
import { estimatorCase, type ObservableCase, solverCase } from '../lib/trace/index.ts'
import { countedOnce, i, noStop } from './observables-learn-cases.ts'

// Who took what: eight users and five items, as rows [user, item].
const taken = { x: stack([mod(i, 8), mod(mul(i, 3), 5)], 1) }
// The same, as the user by item matrix and as the pairs of users and items the algorithms under the recommenders take.
const takenMatrix = where(equal(mod(add(reshape(arange(8), [8, 1]), reshape(arange(5), [1, 5])), 3), 0), 1, 0)
const takenPairs = { users: 8, items: 5, rows: toFlat(mod(i, 8)), cols: toFlat(mod(mul(i, 3), 5)) }

/** The cases of recommenders. */
export const cases: readonly ObservableCase[] = [
  solverCase('slimAlgorithm', () => Rec.slimAlgorithm(takenMatrix, { l1: 0.1, l2: 1 }), { steps: 6 }),
  solverCase('lightGcnAlgorithm', () => Rec.lightGcnAlgorithm(takenPairs, { rank: 4 }), {
    randomSteps: true,
    steps: 6,
    skip: noStop('the steps are a knob: Adam on a ranking loss here has no stop test'),
  }),
  // recommenders: the two that count are one call
  estimatorCase('popularityRecommender', () => Rec.popularityRecommender(), taken, {
    skip: { 'R4.end': countedOnce },
  }),
  estimatorCase('itemKnnRecommender', () => Rec.itemKnnRecommender({ neighbours: 2 }), taken, {
    skip: { 'R4.end': countedOnce },
  }),
  estimatorCase('implicitAlsRecommender', () => Rec.implicitAlsRecommender({ rank: 2, sweeps: 2 }), taken, {
    startOnly: true,
    steps: 4,
    skip: noStop('the sweeps are a knob: alternating least squares here has no stop test'),
  }),
  estimatorCase('userKnnRecommender', () => Rec.userKnnRecommender({ neighbours: 2 }), taken, {
    skip: { 'R4.end': countedOnce },
  }),
  estimatorCase('easeRecommender', () => Rec.easeRecommender({ lambda: 1 }), taken, {
    skip: { 'R4.end': countedOnce },
  }),
  estimatorCase('slimRecommender', () => Rec.slimRecommender({ l1: 0.1, l2: 1, maxSweeps: 6 }), taken, {
    steps: 6,
  }),
  estimatorCase('svdppRecommender', () => Rec.svdppRecommender({ rank: 2, epochs: 4 }), taken, {
    randomSteps: true,
    steps: 4,
    skip: noStop('the epochs are a knob: stochastic gradient descent here has no stop test'),
  }),
  estimatorCase('lightGcnRecommender', () => Rec.lightGcnRecommender({ rank: 4, epochs: 6 }), taken, {
    randomSteps: true,
    steps: 6,
    skip: noStop('the steps are a knob: Adam on a ranking loss here has no stop test'),
  }),
]

/** Indexed exports with no case, and the reason for each. */
export const notCovered: Readonly<Record<string, string>> = {}
