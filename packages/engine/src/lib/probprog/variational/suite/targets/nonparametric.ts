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
  expect: [],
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
  expect: [],
  reference: {
    kind: 'quadrature',
    source:
      'the exact GP posterior of the function values given the length scale, mixed over the length scale on a grid',
  },
})

/** The targets of the `nonparametric` difficulty. */
export const nonparametricTargets: readonly ViTarget[] = [centred, nonCentred]
