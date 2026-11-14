/**
 * The Gaussian process targets: regression with a squared-exponential kernel and an unknown length scale, written once with
 * the function values as the latent vector (a correlated Gaussian prior with a covariance that depends on the length scale)
 * and once non-centred (standard normal latents multiplied by a Cholesky factor of the kernel). The function values are
 * thirteen strongly dependent coordinates and the length scale is positive and skewed; a diagonal guide on the centred form is
 * much too narrow (the audit measured mean errors of 7 to 10 reference sds) and the non-centred form is the one a Gaussian
 * guide can follow. The reference is the exact GP posterior given the length scale, integrated over the length scale by
 * quadrature. The third target fixes the kernel (length scale, variance and noise known), so that the posterior of the function
 * values is the exact GP posterior in closed form: every guide over the function values meets it, and the stochastic variational
 * Gaussian process (`svgp`: a Gaussian over eight inducing values of the sixteen points) is compared with the exact GP, the
 * reference it is built to approach.
 */

import { gram, rbfKernel } from '../../../../kernels/index.ts'
import { inv } from '../../../../numerics/linalg/index.ts'
import { normal as drawNormal, foldIn, type Key } from '../../../../random/index.ts'
import { add, eye, linspace, matmul, mul, reshape, sin, sub, toArray, toFlat, zeros } from '../../../../tensor/index.ts'
import * as d from '../../../model/dists/index.ts'
import { defineModel } from '../../../model/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import {
  gaussianProcessNonCentred,
  gaussianProcessRegression,
  gpPosteriorGivenHyperparameters,
} from '../../../models/gaussian-process.ts'
import { mixtureOracle } from '../../../models/truth.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { coordinates, meanFieldNarrow } from './_shared.ts'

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

const GP_POINTS = 16
const GP_LENGTH_SCALE = 0.7
const GP_VARIANCE = 1
const GP_NOISE = 0.3
const GP_JITTER = 1e-6
const GP_INDUCING = 8

/** The inputs of the fixed-kernel regression: sixteen points on [-3, 3], as the rows of a one-column matrix. */
const gpInputs = (): ReturnType<typeof linspace> => linspace(-3, 3, GP_POINTS)

const gpKernelMatrix = (x: ReturnType<typeof linspace>): ReturnType<typeof gram> =>
  gram(rbfKernel({ lengthScale: GP_LENGTH_SCALE }), reshape(x, [GP_POINTS, 1]), { jitter: GP_JITTER })

/** The covariance of the exact posterior of the function values: `K - K (K + s^2 I)^-1 K`. */
function gpPosteriorCovariance(): ReturnType<typeof gram> {
  const K = gpKernelMatrix(gpInputs())
  return sub(K, matmul(K, matmul(inv(add(K, mul(eye(GP_POINTS), GP_NOISE ** 2))), K))) as never
}

const gpFixedKernel = defineBenchmark({
  name: 'gaussian-process-fixed-kernel-model',
  title: 'Gaussian process regression with a known kernel',
  description:
    'Sixteen noisy observations of a smooth function, a squared-exponential kernel with a known length scale (1), variance (1) and noise sd (0.3): the posterior of the sixteen function values is the exact GP posterior in closed form.',
  tags: ['gaussian-process', 'kernel', 'regression', 'linear-gaussian', 'exact'],
  references: ['Rasmussen and Williams (2006), Gaussian Processes for Machine Learning, chapter 2 (regression)'],
  definition: defineModel('gaussian-process-fixed-kernel', (b) => {
    const x = b.data('x', { dims: ['point'], role: 'covariate' })
    const y = b.data('y', { eventRank: 1, role: 'response' })
    const K = b.custom(
      'rbfGram',
      (args) => gpKernelMatrix((args[0] as { value: ReturnType<typeof linspace> }).value),
      [x],
      { eventRank: 2 },
    )
    const f = b.latent('f', d.multivariateNormal(zeros([GP_POINTS]), { covariance: K }), {
      doc: 'the function at the inputs',
    })
    b.observe(
      'y',
      d.multivariateNormal(f, { covariance: b.const(toArray(mul(eye(GP_POINTS), GP_NOISE ** 2)) as number[][]) }),
      y,
    )
  }),
  generate: (key: Key) => {
    const x = gpInputs()
    const f = add(sin(mul(x, 1.2)), mul(x, 0.2))
    const y = add(f, mul(drawNormal(foldIn(key, 1), [GP_POINTS]), GP_NOISE))
    return {
      data: { x: toFlat(x) as unknown as number[], y: toFlat(y) as unknown as number[] },
      generating: {
        lengthScale: GP_LENGTH_SCALE,
        variance: GP_VARIANCE,
        noise: GP_NOISE,
        inducing: GP_INDUCING,
        f: toFlat(f) as unknown as number[],
      },
    }
  },
  truth: (data) => {
    const x = data.data['x'] as number[]
    const p = gpPosteriorGivenHyperparameters(
      x.map((v) => [v]),
      data.data['y'] as number[],
      { lengthScale: GP_LENGTH_SCALE, variance: GP_VARIANCE, noise: GP_NOISE },
    )
    return {
      kind: 'exact',
      source:
        'the exact GP posterior of the function values: mean K (K + s^2 I)^-1 y, marginal sds of K - K (K + s^2 I)^-1 K (a Cholesky factorisation of K + s^2 I), and the log marginal likelihood log N(y; 0, K + s^2 I)',
      logEvidence: p.logMarginalLikelihood,
      marginals: Object.fromEntries(
        coordinates('f', x.length).map((q, i) => [
          q,
          mixtureOracle(q, [{ weight: 1, mean: p.mean[i] as number, sd: p.sd[i] as number }]),
        ]),
      ),
    }
  },
  plans: () => [],
})

const fixedKernel: ViTarget = defineViTarget({
  name: 'gaussian-process-fixed-kernel',
  difficulty: 'nonparametric',
  title: 'Gaussian process regression with a known kernel',
  summary:
    'Sixteen noisy observations of a smooth function and a squared-exponential kernel with known length scale, variance and noise: the posterior of the function values is the exact GP posterior (a dense Gaussian with strongly dependent neighbours), which every guide that holds a full covariance contains and the stochastic variational GP approximates with eight inducing values.',
  tags: ['nonparametric', 'gaussian-process', 'correlated', 'linear-gaussian', 'exact'],
  model: gpFixedKernel,
  dimension: GP_POINTS,
  external: ['svgp'],
  tolerance: viTolerance(
    'loose',
    'a Gaussian posterior over sixteen strongly dependent values: a guide of the family finds it up to the noise of a stochastic fit at the suite budget, and the sparse process with eight inducing values has a variance above the exact one between its points',
  ),
  expect: [
    meanFieldNarrow(
      gpPosteriorCovariance(),
      'neighbouring function values are strongly dependent, so the diagonal guides keep the means and lose the spread between them',
      ['mean-field', 'mixture', 'structured'],
      0.6,
    ),
    {
      settings: { families: ['variational-gp'] },
      deviation: { shows: { sdRatioAbove: 1.3 }, within: { meanErrorBelow: 1, sdRatioCeiling: 4 } },
      reason:
        'a sparse approximation has a posterior variance above the exact one between its inducing values: with eight of the sixteen points, chosen at random, the sd is up to three times the exact one where no inducing value is near',
    },
  ],
  reference: {
    kind: 'exact',
    source:
      'the exact GP posterior of the function values given the known kernel and noise (a Cholesky factorisation of K + s^2 I) and its log marginal likelihood',
  },
})

/** The targets of the `nonparametric` difficulty. */
export const nonparametricTargets: readonly ViTarget[] = [centred, nonCentred, fixedKernel]
