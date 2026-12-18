/**
 * The exemptions of the observability test of tune: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['studyAlgorithm', 2, 0, 0, 1],
    ['studyAlgorithm:patience', 2, 0, 0, 1],
    ['tpeAlgorithm', 2, 0, 0, 0],
    ['bayesianOptimisationAlgorithm', 2, 0, 4, 0],
    ['bayesianOptimisationAlgorithm:ucb', 2, 0, 4, 0],
    ['bayesianOptimisationAlgorithm:forest', 2, 0, 4, 0],
    ['bayesianOptimisationAlgorithm:constraints', 2, 0, 5, 0],
    ['multiFidelityBayesianOptimisationAlgorithm', 2, 0, 6, 0],
    ['populationBasedTrainingAlgorithm', 1, 0, 4, 0],
    ['populationBasedTrainingAlgorithm:tournament', 1, 0, 4, 0],
    ['bohbAlgorithm', 2, 0, 0, 0],
    ['greedyPortfolioAlgorithm', 2, 0, 3, 0],
    ['simulateSchedule', 1, 0, 0, 0],
    ['gridSearchCv', 0, 0, 0, 0],
    ['randomizedSearchCv', 0, 0, 0, 0],
    ['halvingGridSearchCv', 0, 0, 0, 0],
    ['halvingRandomSearchCv', 0, 0, 0, 0],
    ['tune', 2, 0, 0, 1],
  ],
}
