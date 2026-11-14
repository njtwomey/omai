/**
 * The targets with many coordinates: a fifty-dimensional Gaussian with the correlation of a first-order autoregression (the
 * marginals are closed forms, and so is the width of the best mean-field fit), a logistic regression with thirty features (a
 * smooth posterior with a stored long NUTS run as the reference) and the stochastic-volatility model (thirty correlated
 * log-variances observed through a non-Gaussian likelihood, a point-mass smoother as the reference). What they ask is whether
 * a guide, a loop and an estimator that work on a handful of coordinates still work on dozens: the cost per step, the
 * conditioning of the problem and the noise of the gradient all grow.
 */

import { stochasticVolatility } from '../../../models/series.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { logisticManyFeatures } from './_logistic-features.ts'
import { autoregressiveCovariance, gaussianDensity, meanFieldNarrow, meanFieldSdRatio } from './_shared.ts'

const covariance50 = autoregressiveCovariance(50, 0.9)
const narrow50 = meanFieldSdRatio(covariance50)

const gaussian50: ViTarget = defineViTarget({
  name: 'gaussian-50d-autoregressive',
  difficulty: 'high-dimensional',
  title: 'Gaussian in fifty dimensions, autoregressive correlation 0.9',
  summary: `A zero-mean Gaussian with unit variances and correlation 0.9 to the power of the distance between the coordinates. The marginals are N(0, 1); the best diagonal Gaussian has sd ${narrow50.min.toFixed(2)} to ${narrow50.max.toFixed(2)} of that.`,
  tags: ['high-dimensional', 'gaussian', 'correlated', 'exact'],
  model: gaussianDensity({
    name: 'gaussian-50d-autoregressive',
    title: 'Gaussian in fifty dimensions, autoregressive correlation 0.9',
    description: 'A fifty-dimensional Gaussian with correlation 0.9 to the power of the distance.',
    tags: ['high-dimensional', 'gaussian', 'correlated', 'density', 'exact'],
    covariance: covariance50,
  }),
  dimension: 50,
  // no budget: three times the steps was measured and moves no cell of the grid to agreement (the cells that are not at the
  // tolerance are the sticking-the-landing fits of the full-rank and structured guides, which get wider as they run, the flows and
  // the divergence measures: a problem of those settings in fifty coordinates, not of the number of steps)
  tolerance: viTolerance(
    'loose',
    'a guide with a full covariance contains the target, but fifty coordinates with a condition number of about 150 are not reached by a short stochastic fit: the audit pass criterion',
  ),
  expect: [
    meanFieldNarrow(
      covariance50,
      'fifty neighbouring coordinates are strongly dependent',
      ['mean-field', 'mixture'],
      0.8,
    ),
  ],
  reference: {
    kind: 'exact',
    source: 'the marginals of a Gaussian are normal with the diagonal of the covariance as their variances',
  },
})

const logistic30: ViTarget = defineViTarget({
  name: 'logistic-thirty-features',
  difficulty: 'high-dimensional',
  title: 'Logistic regression with thirty features',
  summary:
    'A hundred and fifty rows, thirty independent standard normal features and N(0, 1) priors on thirty weights: a smooth, log-concave posterior in thirty dimensions with weak correlations. The reference is a stored long run of NUTS.',
  tags: ['high-dimensional', 'glm', 'classification', 'non-conjugate', 'stored-run'],
  model: logisticManyFeatures,
  dimension: 30,
  // measured: at three times the steps five cells that were wrong or unconverged agree (the defaults, importance weighted, Renyi,
  // VIMCO and Adagrad), and two unconverged cells settle as wrong (the full-rank guide, forward KL); the cost is two and a half
  // times the seconds of the target
  budget: 3,
  tolerance: viTolerance(
    'loose',
    'thirty weights fitted by a short stochastic run: the posterior is near Gaussian, and the largest of thirty errors is held to the audit pass criterion',
  ),
  expect: [
    {
      settings: { families: ['laplace'] },
      deviation: { shows: { meanErrorAbove: 0.6 }, within: { meanErrorBelow: 2.5, sdRatioFloor: 0.5 } },
      reason:
        'the Laplace mean is the mode, and the mode of a logistic posterior is not its mean: in thirty dimensions the largest of the thirty shifts is about one reference sd, while the sds are right (0.87 to 0.95 of the reference)',
    },
  ],
  reference: {
    kind: 'reference',
    source:
      'a stored long run of NUTS (4 chains, 1000 warm-up and 1500 draws each, seed 11; the divergences, R-hat and effective sample size are in _logistic-features.ts)',
  },
})

const volatility: ViTarget = defineViTarget({
  name: 'stochastic-volatility',
  difficulty: 'high-dimensional',
  title: 'Stochastic volatility, thirty steps',
  summary:
    'The log-variance follows an autoregression with known parameters and scales Gaussian returns: thirty correlated latent states observed through a non-Gaussian likelihood, a scan over time. The reference is a point-mass smoother (quadrature of each state on a grid, forward and backward).',
  tags: ['high-dimensional', 'state-space', 'time-series', 'non-gaussian', 'quadrature'],
  model: stochasticVolatility,
  dimension: 30,
  // measured: at twice the steps the low-rank and structured guides agree, where at the plain budget they were wrong and unconverged;
  // three times the steps adds little more and costs half as much again; the cost of twice is about twice the seconds of the target
  budget: 2,
  tolerance: viTolerance(
    'loose',
    'thirty correlated states: neighbours are dependent, so a diagonal guide is narrow, and the likelihood is not Gaussian in the state',
  ),
  expect: [
    {
      settings: { families: ['mean-field', 'mixture'] },
      deviation: { shows: { sdRatioBelow: 0.6 }, within: { meanErrorBelow: 1, sdRatioFloor: 0.15 } },
      reason:
        'neighbouring log-variances are strongly correlated (an autoregression with coefficient 0.95), so independent coordinates have an sd of 0.3 to 0.7 of the reference (the suite measured 0.28 to 0.6 for the mean-field guide)',
    },
  ],
  reference: {
    kind: 'quadrature',
    source: 'a point-mass smoother: the filtering and smoothing recursions on a grid of 800 points per state',
  },
})

/** The targets of the `high-dimensional` difficulty. */
export const highDimensionalTargets: readonly ViTarget[] = [gaussian50, logistic30, volatility]
