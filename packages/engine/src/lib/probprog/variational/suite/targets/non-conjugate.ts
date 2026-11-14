/**
 * The targets with a likelihood that is not conjugate to its prior: Bayesian logistic regression (three coefficients), Poisson
 * regression with a log link (two coefficients) and item-response scoring (twelve independent abilities under a logistic link).
 * The posteriors are smooth, log-concave and close to normal; in the regressions the coefficients are correlated, so a diagonal
 * guide is too narrow (a mean-field fit of the Poisson regression has sd ratios of 0.34 to 0.46 in the audit) and a full-rank
 * guide is nearly exact; the abilities are independent, so the mean-field family is right in form. The references are
 * quadratures.
 */

import { logisticRegression, poissonRegression } from '../../../models/glm.ts'
import { itemResponseScoring } from '../../../models/irt.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const logistic: ViTarget = defineViTarget({
  name: 'logistic-regression',
  difficulty: 'non-conjugate',
  title: 'Logistic regression, three coefficients',
  summary:
    'Fifty rows, an intercept and two covariates, a N(0, 4) prior on the weights: a smooth, log-concave posterior in three dimensions with a grid reference.',
  tags: ['non-conjugate', 'glm', 'classification', 'three-dimensional', 'quadrature'],
  model: logisticRegression,
  dimension: 3,
  tolerance: viTolerance(
    'gaussian-like',
    'near Gaussian at this sample size; the coefficients are correlated, so a diagonal guide is slightly narrow (0.90 in the audit)',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source: 'the posterior of the three weights on a grid of 31 points per axis with one refinement',
  },
})

const poisson: ViTarget = defineViTarget({
  name: 'poisson-regression',
  difficulty: 'non-conjugate',
  title: 'Poisson regression with a log link',
  summary:
    'Counts with an intercept and one covariate on the log scale: a strongly correlated two-dimensional posterior, so a diagonal guide is much too narrow.',
  tags: ['non-conjugate', 'glm', 'counts', 'correlated', 'two-dimensional', 'quadrature'],
  model: poissonRegression,
  dimension: 2,
  budget: 3,
  tolerance: viTolerance('gaussian-like', 'near Gaussian; a guide with a full covariance contains it'),
  expect: [
    {
      settings: { families: ['mean-field', 'mixture', 'structured'] },
      deviation: { shows: { sdRatioBelow: 0.6 }, within: { meanErrorBelow: 0.5, sdRatioFloor: 0.2 } },
      reason:
        'the intercept and the slope of a log-linear model are strongly correlated, so independent coordinates are too narrow (the audit measured sd ratios of 0.34 to 0.46 for the mean-field guide)',
    },
    {
      settings: { optimisers: ['sgd'] },
      ends: 'diverged',
      reason:
        'plain SGD has no step size of its own: the gradient of the summed log density of a log-linear model is large, so a rate of 0.01 is beyond twice the inverse curvature and the run is flagged diverged within two steps (a rate of 3e-4 converges, with a mean error of 0.01, and is the wrong rate for the other targets); an adaptive optimiser needs no such tuning',
    },
  ],
  reference: { kind: 'quadrature', source: 'the posterior of the two coefficients on a two-dimensional grid' },
})

const irt: ViTarget = defineViTarget({
  name: 'item-response-scoring',
  difficulty: 'non-conjugate',
  title: 'Item-response scoring',
  summary:
    'Twelve respondents answer eight items of known difficulty and discrimination through a logistic link: twelve independent near-normal posteriors, so the mean-field family is right in form.',
  tags: ['non-conjugate', 'logistic', 'item-response', 'plates', 'quadrature'],
  model: itemResponseScoring,
  dimension: 12,
  tolerance: viTolerance(
    'gaussian-like',
    'twelve independent near-normal posteriors; the audit measured mean errors of 0.2 to 0.6 and sd ratios of 0.8 to 1.3',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source:
      'a one-dimensional quadrature of the posterior of each respondent (the abilities are independent given the known items)',
  },
})

/** The targets of the `non-conjugate` difficulty. */
export const nonConjugateTargets: readonly ViTarget[] = [logistic, poisson, irt]
