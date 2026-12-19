/**
 * The exemptions of the observability test of networks: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R2.description',
      why: 'L-F07: a path has no description (O-F09)',
      cases: ['progressiveKan'],
    },
    {
      rule: 'R2.direction',
      why: 'L-F09: an objective or stationarity scalar has no direction (O-F09)',
      cases: ['progressiveKan', 'dpSgdAlgorithm', 'gradientLeakageAlgorithm'],
    },
    {
      rule: 'R2.shape',
      why: 'L-F08: a tensor has no declared shape (O-F09)',
      cases: ['dpSgdAlgorithm', 'modelInversionAlgorithm', 'gradientLeakageAlgorithm'],
    },
    {
      rule: 'R3.objective',
      why: 'L-F05: no metric carries the quantity objective (O-F02)',
      cases: ['modelInversionAlgorithm'],
    },
    {
      rule: 'R4.reason',
      why: 'L-F02: a run that did not converge ends with no reason (O-F01)',
      cases: ['domainAdaptationAlgorithm', 'dpSgdAlgorithm', 'modelInversionAlgorithm', 'gradientLeakageAlgorithm'],
    },
  ],
  bases: [
    {
      rule: 'R2.description',
      base: 'observableTrainer',
      why: 'L-F07: a path has no description (O-F09)',
    },
    {
      rule: 'R2.direction',
      base: 'observableTrainer',
      why: 'L-F09: an objective or stationarity scalar has no direction (O-F09)',
    },
    {
      rule: 'R2.shape',
      base: 'observableTrainer',
      why: 'L-F08: a tensor has no declared shape (O-F09)',
    },
  ],
  floors: [
    ['echoStateNetwork', 0, 0, 2, 0],
    ['lastLayerLaplaceEstimator', 0, 0, 2, 0],
    ['mlpClassifier', 1, 0, 0, 2],
    ['mlpRegressor', 1, 0, 0, 2],
    ['autoencoder', 2, 0, 14, 2],
    ['variationalAutoencoder', 2, 0, 15, 2],
    ['vectorQuantisedAutoencoder', 2, 0, 17, 2],
    ['simclr', 2, 0, 18, 2],
    ['byol', 2, 0, 28, 2],
    ['metricEncoder', 4, 0, 2, 1],
    ['fewShotNetwork', 2, 0, 6, 1],
    ['dualEncoder', 4, 0, 2, 1],
    ['semiSupervisedClassifier', 2, 0, 2, 1],
    ['conditionalVariationalAutoencoder', 2, 0, 15, 2],
    ['gcnClassifier', 1, 0, 3, 1],
    ['graphClassifier', 3, 0, 5, 1],
    ['graphRegressor', 3, 0, 5, 1],
    ['graphAutoencoder', 4, 0, 2, 1],
    ['variationalGraphAutoencoder', 5, 0, 3, 1],
    ['federatedAveragingAlgorithm', 0, 0, 1, 0],
    ['continualAlgorithm', 2, 0, 2, 0],
    ['physicsInformedOscillator', 2, 0, 8, 2],
    ['federatedClassifier', 2, 0, 2, 1],
    ['continualClassifier', 2, 0, 2, 1],
    ['neuralOdeClassifier', 1, 0, 0, 2],
    ['progressiveKan', 1, 0, 0, 4],
    ['bayesByBackpropClassifier', 1, 0, 0, 2],
    ['bayesByBackpropRegressor', 1, 0, 0, 2],
    ['imageClassifier', 1, 0, 0, 2],
    ['sequenceModelTrainer', 1, 0, 0, 2],
    ['domainAdaptationAlgorithm', 2, 0, 0, 0],
    ['dpSgdAlgorithm', 0, 0, 0, 0],
    ['modelInversionAlgorithm', 0, 0, 0, 0],
    ['gradientLeakageAlgorithm', 0, 0, 0, 0],
    ['physicsInformedAlgorithm', 5, 0, 4, 0],
    ['contrastiveDualEncoderAlgorithm', 4, 0, 2, 0],
    ['contrastiveDualEncoder', 4, 0, 2, 1],
    ['physicsInformedNetwork', 5, 0, 4, 1],
  ],
}
