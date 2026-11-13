/**
 * The targets with a closed-form posterior: a normal mean with known noise, a gamma rate with Poisson counts and a Bayesian
 * linear regression with known noise and two nearly collinear covariates (a Gaussian posterior over three coefficients with a
 * strong correlation). Every guide that can represent the posterior must find it; they are the targets on which a
 * disagreement is a defect of the estimator or the optimiser and not of the family. The reference is the conjugate posterior and
 * its evidence.
 */

import { inv } from '../../../../numerics/linalg/index.ts'
import { normal as drawNormal, foldIn, type Key } from '../../../../random/index.ts'
import {
  add,
  concat,
  div,
  eye,
  matmul,
  mul,
  ones,
  reshape,
  take,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../../../tensor/index.ts'
import { dists as d, defineModel } from '../../../model/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { gammaPoisson, normalNormal } from '../../../models/conjugate.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { gaussianOracles, meanFieldNarrow } from './_shared.ts'

const normalMean: ViTarget = defineViTarget({
  name: 'normal-normal-mean',
  difficulty: 'conjugate',
  title: 'Normal mean with known noise',
  summary:
    'The mean of twelve normal observations with known sd 1.5 under a N(0, 4) prior: the posterior is normal in closed form.',
  tags: ['conjugate', 'gaussian', 'one-dimensional', 'exact'],
  model: normalNormal,
  dimension: 1,
  tolerance: viTolerance(
    'family',
    'a normal posterior and a normal guide: the fit is the posterior up to the noise of the optimiser (an sd ratio of 0.94 is what Adam at a fixed step gives)',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source: 'the N(m_n, s_n^2) posterior and the evidence of the conjugate normal pair (probprog/validation/exact.ts)',
  },
})

const gammaRate: ViTarget = defineViTarget({
  name: 'gamma-poisson-rate',
  difficulty: 'conjugate',
  title: 'Gamma rate with Poisson counts',
  summary:
    'A Poisson rate with a gamma prior and counts: the posterior is a gamma, skewed, on the positive axis, so a normal on the log scale is close and not exact.',
  tags: ['conjugate', 'positive', 'skewed', 'one-dimensional', 'exact'],
  model: gammaPoisson,
  dimension: 1,
  tolerance: viTolerance(
    'skewed',
    'the gamma posterior is skewed; a normal on the log rate keeps the location and loses a little of the spread (mean errors of 0.3 to 0.4 appear with one particle)',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source:
      'the Gamma(a + sum y, b + n) posterior and the evidence of the conjugate gamma-Poisson pair (probprog/validation/exact.ts)',
  },
})

const NOISE = 1
const PRIOR_SD = 2
const ROWS = 30

/** Thirty rows: an intercept, a covariate and a second covariate that is the first one plus a little noise. */
function collinearDesign(key: Key): ReturnType<typeof concat> {
  const z = drawNormal(foldIn(key, 0), [ROWS, 2])
  const first = take(z, [0], 1)
  const second = add(mul(first, 0.95), mul(take(z, [1], 1), 0.3))
  return concat([ones([ROWS, 1]), reshape(first, [ROWS, 1]), reshape(second, [ROWS, 1])], 1)
}

/** The Gaussian posterior of the regression for given data: the covariance `(X^T X / s^2 + I / t^2)^-1` and the mean `covariance X^T y / s^2`. */
function regressionPosterior(X: number[][], y: number[]): { readonly covariance: Value; readonly mean: Value } {
  const Xt = transpose(X as never)
  const precision = add(div(matmul(Xt, X), NOISE ** 2), mul(eye(3), 1 / PRIOR_SD ** 2))
  const covariance = inv(precision)
  return { covariance, mean: matmul(covariance, div(matmul(Xt, y), NOISE ** 2)) }
}

const regressionModel = defineBenchmark({
  name: 'linear-regression-collinear-model',
  title: 'Linear regression with two nearly collinear covariates',
  description:
    'Thirty rows, an intercept and two covariates that are almost the same, known noise sd 1 and a N(0, 4) prior on the three weights: a Gaussian posterior with a strong negative correlation between the two slopes.',
  tags: ['conjugate', 'gaussian', 'linear-gaussian', 'correlated', 'three-dimensional', 'exact'],
  references: [
    'Gelman et al., Bayesian Data Analysis, 3rd ed., chapter 14 (Bayesian linear regression, known variance)',
  ],
  definition: defineModel('linear-regression-collinear', (m) => {
    const n = m.range('row')
    const f = m.range('feature', { size: 3 })
    const X = m.data('X', { dims: [n, f], role: 'covariate' })
    const y = m.data('y', { dims: [n], role: 'response' })
    const w = m.latent('w', d.normal(0, PRIOR_SD), { dims: [f], doc: 'the intercept and the two slopes' })
    m.observe('y', d.normal(X.matmul(w), NOISE), y)
  }),
  generate: (key: Key) => {
    const X = collinearDesign(key)
    const truth = [0.5, 1, -0.5]
    const noise = drawNormal(foldIn(key, 1), [ROWS])
    const y = add(matmul(X, truth), mul(noise, NOISE))
    return { data: { X: toArray(X), y: toFlat(y) as unknown as number[] }, generating: { w: truth } }
  },
  truth: (data) => {
    const { covariance, mean } = regressionPosterior(data.data['X'] as number[][], data.data['y'] as number[])
    return {
      kind: 'exact',
      source:
        'the Gaussian posterior of Bayesian linear regression with known noise: covariance (X^T X / s^2 + I / t^2)^-1, mean covariance X^T y / s^2',
      marginals: gaussianOracles('w', covariance, mean),
    }
  },
  plans: () => [],
})

const regression: ViTarget = defineViTarget({
  name: 'linear-regression-collinear',
  difficulty: 'conjugate',
  title: 'Linear regression with nearly collinear covariates',
  summary:
    'Thirty rows, an intercept and two covariates that are almost the same, known noise and a normal prior: the posterior is Gaussian in closed form, with a strong negative correlation between the two slopes, so a diagonal guide is too narrow by a known factor.',
  tags: ['conjugate', 'gaussian', 'correlated', 'three-dimensional', 'exact'],
  model: regressionModel,
  dimension: 3,
  tolerance: viTolerance('family', 'a Gaussian posterior: a guide with a full covariance contains it'),
  expect: [
    meanFieldNarrow(
      regressionPosterior(regressionModel.data.data['X'] as number[][], regressionModel.data.data['y'] as number[])
        .covariance,
      'the two slopes are almost the same covariate, so their posterior is a thin ridge; the structured guide treats the plated weights as independent, like the mean-field one',
      ['mean-field', 'mixture', 'structured'],
    ),
  ],
  reference: {
    kind: 'exact',
    source:
      'the Gaussian posterior of Bayesian linear regression with known noise (dense linear algebra on the 3 x 3 precision)',
  },
})

/** The targets of the `conjugate` difficulty. */
export const conjugateTargets: readonly ViTarget[] = [normalMean, gammaRate, regression]
