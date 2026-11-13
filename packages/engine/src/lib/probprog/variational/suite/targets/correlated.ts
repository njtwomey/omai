/**
 * The targets whose difficulty is dependence between the coordinates: a two-dimensional and a ten-dimensional Gaussian with a
 * strong correlation (their marginals are closed forms, and so is the width of the best mean-field fit: a mean-field guide
 * has the right mean and is too narrow by a known factor), Haario's banana (a curved ridge) and the linear-Gaussian state space
 * (neighbouring states are correlated, the Kalman smoother is the reference). A guide with a full covariance can be exact on the
 * Gaussians; a diagonal one cannot, and the targets declare by how much.
 */

import { banana } from '../../../models/geometry.ts'
import { ar1StateSpace } from '../../../models/state-space.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { equicorrelation, gaussianDensity, meanFieldNarrow, meanFieldSdRatio } from './_shared.ts'

const RHO_2D = 0.95
const cov2 = equicorrelation(2, RHO_2D)
const cov10 = equicorrelation(10, 0.9)
const narrow2 = meanFieldSdRatio(cov2)
const narrow10 = meanFieldSdRatio(cov10)

const gaussian2d: ViTarget = defineViTarget({
  name: 'gaussian-2d-correlated',
  difficulty: 'correlated',
  title: 'Gaussian in two dimensions, correlation 0.95',
  summary: `A zero-mean bivariate Gaussian with unit variances and correlation ${RHO_2D}. The marginals are N(0, 1); the best diagonal Gaussian has sd ${narrow2.min.toFixed(2)} of that.`,
  tags: ['correlated', 'gaussian', 'two-dimensional', 'exact'],
  model: gaussianDensity({
    name: 'gaussian-2d-correlated',
    title: 'Gaussian in two dimensions, correlation 0.95',
    description: `A bivariate Gaussian with correlation ${RHO_2D}.`,
    tags: ['correlated', 'gaussian', 'two-dimensional', 'density', 'exact'],
    covariance: cov2,
  }),
  dimension: 2,
  tolerance: viTolerance(
    'family',
    'a Gaussian target: a guide with a full covariance contains it, so the fit is the target up to the noise of the optimiser',
  ),
  expect: [meanFieldNarrow(cov2, 'the dependence between the two coordinates is not representable')],
  reference: {
    kind: 'exact',
    source: 'the marginals of a Gaussian are normal with the diagonal of the covariance as their variances',
  },
})

const gaussian10d: ViTarget = defineViTarget({
  name: 'gaussian-10d-correlated',
  difficulty: 'correlated',
  title: 'Gaussian in ten dimensions, equal correlation 0.9',
  summary: `A zero-mean Gaussian with unit variances and correlation 0.9 between every pair. The marginals are N(0, 1); the best diagonal Gaussian has sd ${narrow10.min.toFixed(2)} of that, and a diagonal plus rank-one covariance is exact.`,
  tags: ['correlated', 'gaussian', 'exact'],
  model: gaussianDensity({
    name: 'gaussian-10d-correlated',
    title: 'Gaussian in ten dimensions, equal correlation 0.9',
    description: 'A ten-dimensional Gaussian with equal correlation 0.9 between every pair.',
    tags: ['correlated', 'gaussian', 'density', 'exact'],
    covariance: cov10,
  }),
  dimension: 10,
  tolerance: viTolerance('family', 'a Gaussian target: a guide with a full or a low-rank covariance contains it'),
  expect: [meanFieldNarrow(cov10, 'ten coordinates share one direction that a diagonal guide cannot represent')],
  reference: {
    kind: 'exact',
    source: 'the marginals of a Gaussian are normal with the diagonal of the covariance as their variances',
  },
})

const bananaTarget: ViTarget = defineViTarget({
  name: 'banana',
  difficulty: 'correlated',
  title: "Haario's banana",
  summary:
    'A curved ridge in two dimensions: x0 ~ N(0, 4), x1 given x0 ~ N(0.5 (x0^2 - 4), 1). The dependence is nonlinear, so no Gaussian has it.',
  tags: ['correlated', 'curved', 'two-dimensional', 'non-gaussian', 'analytic'],
  model: banana,
  dimension: 2,
  tolerance: viTolerance(
    'skewed',
    'a curved ridge has a skew a Gaussian family does not hold; a flow can follow part of it',
  ),
  expect: [
    {
      settings: { families: ['mean-field', 'full-rank', 'low-rank', 'laplace', 'pathfinder', 'structured', 'mixture'] },
      deviation: { shows: { sdRatioBelow: 0.7, meanErrorAbove: 0.4 }, within: { meanErrorBelow: 1.5 } },
      reason:
        'a Gaussian or a mixture of diagonal Gaussians cannot follow a curved ridge: the spread of x1 is 0.3 to 0.6 of the target and the mean of x1 is pulled (the audit measured sd ratios of 0.31 to 0.49 and mean errors of 0.45 to 0.53 for every one-Gaussian guide)',
    },
  ],
  reference: {
    kind: 'analytic',
    source:
      'x0 is N(0, 4) exactly and x1 has mean 0 and variance 9; the CDF of x1 is the empirical one of 100,000 iid draws of the exact sampler',
  },
})

const stateSpace: ViTarget = defineViTarget({
  name: 'ar1-state-space',
  difficulty: 'correlated',
  title: 'AR(1) state with noisy readings, twelve steps',
  summary:
    'A stationary autoregressive state observed with noise: the posterior of the twelve states is Gaussian with strongly correlated neighbours, and the Kalman smoother (dense conditioning) is the reference.',
  tags: ['correlated', 'gaussian', 'time-series', 'linear-gaussian', 'exact'],
  model: ar1StateSpace,
  dimension: 12,
  tolerance: viTolerance(
    'family',
    'a Gaussian target: a full-covariance guide contains it, and the correlation of neighbours is moderate, so a diagonal guide is within the same tolerance',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source:
      'dense Gaussian conditioning of the joint of the states and the observations (the posterior mean S (S + R)^-1 y)',
  },
})

/** The targets of the `correlated` difficulty. */
export const correlatedTargets: readonly ViTarget[] = [gaussian2d, gaussian10d, bananaTarget, stateSpace]
