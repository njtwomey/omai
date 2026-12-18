/**
 * The exemptions of the observability test of gam: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  bases: [
    {
      rule: 'R2.description',
      base: 'observableTrainer',
      why: 'day one: a path has no description (O-F09)',
    },
    {
      rule: 'R2.direction',
      base: 'observableTrainer',
      why: 'day one: an objective or stationarity scalar has no direction (O-F09)',
    },
    {
      rule: 'R2.shape',
      base: 'observableTrainer',
      why: 'day one: a tensor has no declared shape (O-F09)',
    },
    {
      rule: 'R14',
      base: 'observableTrainer',
      why: 'D1 (F1): the trainer base makes fitAlgorithm with a key from make(), and its minibatch order and dropout come from that key, which a fork on another seed keeps',
    },
  ],
  floors: [
    ['gamAlgorithm', 3, 0, 2, 0],
    ['expectileGamAlgorithm', 2, 0, 2, 0],
    ['gamOuterAlgorithm', 4, 0, 2, 0],
    ['gamOuterAlgorithm:gcv', 3, 0, 2, 0],
    ['backfittingAlgorithm', 2, 0, 1, 0],
    ['extendedAlgorithm', 2, 0, 3, 0],
    ['gamlssAlgorithm', 3, 0, 2, 0],
    ['gamlssAlgorithm:newton', 3, 0, 2, 0],
    ['posteriorSampler', 2, 0, 1, 0],
    ['expectileGam', 2, 0, 2, 1],
    ['gam', 4, 0, 2, 1],
    ['gam:outer', 5, 0, 2, 1],
    ['gamClassifier', 4, 0, 2, 1],
    ['additiveRegressor', 1, 0, 0, 2],
    ['additiveClassifier', 1, 0, 0, 2],
    ['additiveDistribution', 1, 0, 0, 2],
    ['fitGam', 3, 0, 2, 0],
    ['fitGamOuter', 4, 0, 2, 0],
    ['fitExtended', 2, 0, 3, 0],
    ['fitGamlss', 3, 0, 2, 0],
  ],
}
