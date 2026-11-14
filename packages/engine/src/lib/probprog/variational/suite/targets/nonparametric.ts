/**
 * The Gaussian process targets: regression with a squared-exponential kernel and an unknown length scale, written once with
 * the function values as the latent vector (a correlated Gaussian prior with a covariance that depends on the length scale)
 * and once non-centred (standard normal latents multiplied by a Cholesky factor of the kernel). The function values are
 * thirteen strongly dependent coordinates and the length scale is positive and skewed; a diagonal guide on the centred form is
 * much too narrow (the audit measured mean errors of 7 to 10 reference sds) and the non-centred form is the one a Gaussian
 * guide can follow. The reference is the exact GP posterior given the length scale, integrated over the length scale by
 * quadrature.
 */

import { gaussianProcessNonCentred, gaussianProcessRegression } from '../../../models/gaussian-process.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const centred: ViTarget = defineViTarget({
  name: 'gaussian-process-regression',
  difficulty: 'nonparametric',
  title: 'Gaussian process regression, centred',
  summary:
    'Thirteen noisy observations of a smooth function, a squared-exponential kernel with a log-normal length scale: the latents are the length scale and the thirteen function values with a dense covariance that depends on the length scale.',
  tags: ['nonparametric', 'gaussian-process', 'correlated', 'centred', 'quadrature'],
  model: gaussianProcessRegression,
  dimension: 14,
  tolerance: viTolerance(
    'loose',
    'the function values are tied to the length scale as in a funnel; the guides that fit it are within the audit pass criterion only when the length scale is found',
  ),
  expect: [
    {
      settings: { families: ['pathfinder'] },
      deviation: { shows: { meanErrorAbove: 1.5 }, within: { meanErrorBelow: 6, sdRatioFloor: 0.1 } },
      reason:
        'the function values are tied to the length scale as in a funnel: the paths climb towards the long length scales where the kernel is nearly singular, and the best normal along them is narrow in ell and off its mean by about two reference sds (a history of every coordinate and 100 iterations leave it at 1.9)',
    },
    {
      settings: { families: ['laplace'] },
      deviation: { shows: { meanErrorAbove: 1.5 }, within: { meanErrorBelow: 12 } },
      reason:
        'the function values are tied to the length scale as in a funnel: the mode of the joint density over (ell, f) is at a long length scale where the kernel is nearly singular, and the optimiser ends there with a small gradient and a covariance of condition number 1e5, so the length scale is several reference sds off (the mode of the joint density is not the mode of the marginal of ell)',
    },
  ],
  reference: {
    kind: 'quadrature',
    source:
      'the exact GP posterior of the function values given the length scale, mixed over the length scale on a grid (a law-of-total-variance marginal)',
  },
})

const nonCentred: ViTarget = defineViTarget({
  name: 'gaussian-process-non-centred',
  difficulty: 'nonparametric',
  title: 'Gaussian process regression, non-centred',
  summary:
    'The same process with f = L(ell) z for a standard normal z: the dependence on the length scale moves from the density into the transform, which is the form a Gaussian guide can follow.',
  tags: ['nonparametric', 'gaussian-process', 'non-centred', 'quadrature'],
  model: gaussianProcessNonCentred,
  dimension: 14,
  tolerance: viTolerance(
    'loose',
    'a non-centred Gaussian process: the length scale is skewed and the function values depend on it through the transform',
  ),
  expect: [
    {
      settings: { families: ['pathfinder'] },
      deviation: { shows: { meanErrorAbove: 0.6 }, within: { meanErrorBelow: 1.5, sdRatioFloor: 0.5 } },
      reason:
        'the length scale is positive and skewed: the best normal along the path is a Gaussian in log ell, and its mean is 0.6 to 0.7 reference sds off the posterior mean, at the edge of the tolerance for any history length (0.4 to 0.7 for 14 to 20 pairs and 40 to 100 iterations)',
    },
    {
      settings: { optimisers: ['sgd'] },
      deviation: { shows: { meanErrorAbove: 0.8 }, within: { meanErrorBelow: 3 } },
      reason:
        'plain SGD has no step size of its own: at 0.01 the length scale (stiff, since the function values depend on it through the Cholesky factor) ends about one reference sd off at the budget with spreads of 0.3 to 1.7 of the reference, and a smaller rate is slower still; an adaptive optimiser needs no such tuning',
    },
    {
      settings: { families: ['laplace'] },
      deviation: {
        shows: { meanErrorAbove: 0.8, sdRatioAbove: 1.5 },
        within: { meanErrorBelow: 5, sdRatioCeiling: 6 },
      },
      reason:
        'the length scale is positive and skewed and the mode of the joint density over (ell, z) is not the mode of its marginal: the Gaussian in log ell is centred off the posterior and is wider than it, and the function values inherit both',
    },
  ],
  reference: {
    kind: 'quadrature',
    source:
      'the exact GP posterior of the function values given the length scale, mixed over the length scale on a grid',
  },
})

/** The targets of the `nonparametric` difficulty. */
export const nonparametricTargets: readonly ViTarget[] = [centred, nonCentred]
