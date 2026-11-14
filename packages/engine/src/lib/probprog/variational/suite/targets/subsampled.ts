/**
 * The target whose likelihood is a plate too large to read at every step: a linear regression with known noise on two thousand
 * rows, written as a program that reads its data by the plate's indices, so that the fits which can draw minibatches (the
 * `subsample` knob of the variational methods, a batch of a hundred here) do, and the others read all the rows. The posterior is
 * Gaussian in closed form, so the reference is the posterior of ALL the data: a minibatch fit must find it, with the noise of the
 * batches in its gradient and a posterior sd (0.02) a fifth of the guide's initial scale.
 */

import { compose, normal } from '../../../../dists/index.ts'
import { normal as drawNormal, foldIn, type Key } from '../../../../random/index.ts'
import { add, concat, matmul, mul, ones, take, tensor, toArray, toFlat, zeros } from '../../../../tensor/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { observe, plate, sample } from '../../../primitives.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { gaussianOracles, gaussianRegressionPosterior } from './_shared.ts'

const ROWS = 2000
const NOISE = 1
const PRIOR_SD = 2
const BATCH = 100
const WEIGHTS = [0.5, 1, -0.5]

const regressionLarge = defineBenchmark({
  name: 'linear-regression-large-data',
  title: 'Linear regression on two thousand rows',
  description:
    'An intercept and two independent covariates on two thousand rows, known noise sd 1 and a N(0, 4) prior on the three weights, written as a program that reads its rows by the indices of the plate; the posterior is Gaussian in closed form.',
  tags: ['subsampled', 'conjugate', 'gaussian', 'linear-gaussian', 'large-data', 'exact'],
  references: [
    'Gelman et al., Bayesian Data Analysis, 3rd ed., chapter 14 (Bayesian linear regression, known variance)',
    'Hoffman, Blei, Wang and Paisley (2013), Stochastic variational inference (minibatches of a large plate)',
  ],
  program: (data) => {
    const X = tensor(data.data['X'] as number[][])
    const y = tensor(data.data['y'] as number[])
    return () => {
      const w = sample('w', compose.independent(normal(zeros([3]), PRIOR_SD), 1))
      plate('row', ROWS, (idx) => observe('y', normal(matmul(take(X, idx, 0), w), NOISE), take(y, idx, 0)))
    }
  },
  generate: (key: Key) => {
    const z = drawNormal(foldIn(key, 0), [ROWS, 2])
    const X = concat([ones([ROWS, 1]), z], 1)
    const noise = drawNormal(foldIn(key, 1), [ROWS])
    const y = add(matmul(X, tensor(WEIGHTS)), mul(noise, NOISE))
    return { data: { X: toArray(X), y: toFlat(y) as unknown as number[] }, generating: { w: WEIGHTS } }
  },
  truth: (data) => {
    const { covariance, mean } = gaussianRegressionPosterior(
      data.data['X'] as number[][],
      data.data['y'] as number[],
      NOISE,
      PRIOR_SD,
    )
    return {
      kind: 'exact',
      source: `the Gaussian posterior of Bayesian linear regression with known noise on all ${ROWS} rows: covariance (X^T X / s^2 + I / t^2)^-1, mean covariance X^T y / s^2`,
      marginals: gaussianOracles('w', covariance, mean),
    }
  },
  plans: () => [],
})

const target: ViTarget = defineViTarget({
  name: 'linear-regression-large-data',
  difficulty: 'subsampled',
  title: 'Linear regression on two thousand rows, minibatches of a hundred',
  summary:
    'An intercept and two covariates on two thousand rows with known noise: the likelihood is a plate of two thousand that the fits draw a hundred rows of at each step (an unbiased estimate of the ELBO with the noise of the batch), and the reference is the posterior of all the rows.',
  tags: ['subsampled', 'conjugate', 'gaussian', 'three-dimensional', 'large-data', 'exact'],
  model: regressionLarge,
  dimension: 3,
  subsample: BATCH,
  budget: 6,
  tolerance: viTolerance(
    'loose',
    'a Gaussian posterior with a standard deviation of 0.02, a fifth of the guide start: the last iterate of a fit with the noise of a batch of a hundred rows wanders by a good part of a reference sd',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source:
      'the Gaussian posterior of Bayesian linear regression with known noise on all the rows (dense linear algebra on the 3 x 3 precision)',
  },
})

/** The targets of the `subsampled` difficulty. */
export const subsampledTargets: readonly ViTarget[] = [target]
