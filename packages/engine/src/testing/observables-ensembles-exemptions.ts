/**
 * The exemptions of the observability test of ensembles: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['averagingAlgorithm', 4, 0, 1, 0],
    ['randomTreesEmbeddingAlgorithm', 0, 0, 0, 0],
    ['refitForestAlgorithm', 2, 0, 1, 0],
    ['refreshBoostingAlgorithm', 2, 0, 1, 0],
    ['bartAlgorithm', 1, 0, 2, 0],
    ['bart', 1, 0, 2, 1],
    ['adaBoostClassifier', 3, 0, 1, 2],
    ['adaBoostClassifier:perfect-member', 3, 0, 1, 2],
    ['adaBoostRegressor', 3, 0, 1, 2],
    ['rusBoostClassifier', 3, 0, 1, 2],
    ['baggingClassifier', 4, 0, 1, 1],
    ['baggingRegressor', 4, 0, 1, 1],
    ['balancedBaggingClassifier', 4, 0, 1, 1],
    ['easyEnsembleClassifier', 4, 0, 1, 1],
    ['balancedRandomForestClassifier', 4, 0, 2, 1],
    ['randomForestClassifier', 4, 0, 2, 1],
    ['randomForestRegressor', 4, 0, 2, 1],
    ['extraTreesClassifier', 4, 0, 2, 1],
    ['extraTreesRegressor', 4, 0, 2, 1],
    ['randomTreesEmbedding', 0, 0, 0, 1],
    ['quantileForest', 4, 0, 2, 1],
    ['explainableBoostingRegressor', 1, 0, 1, 1],
    ['explainableBoostingClassifier', 1, 0, 1, 1],
    ['gradientBoostingRegressor', 3, 0, 3, 3],
    ['gradientBoostingRegressor:early-stopping', 3, 0, 3, 3],
    ['gradientBoostingClassifier', 3, 0, 3, 3],
    ['gradientBoostingSurvival', 3, 0, 3, 3],
    ['histGradientBoostingRegressor', 3, 0, 3, 3],
    ['histGradientBoostingClassifier', 3, 0, 3, 3],
    ['ngboost', 1, 0, 0, 1],
    ['votingClassifier', 3, 0, 4, 1],
    ['votingRegressor', 3, 0, 4, 1],
    ['stackingClassifier', 3, 0, 4, 1],
    ['stackingRegressor', 3, 0, 4, 1],
    ['explainableBoosting', 1, 0, 1, 0],
    ['trAdaBoostClassifier', 1, 0, 1, 1],
  ],
}
