/**
 * Bayesian logistic regression by the Laplace approximation (Bishop, PRML 4.5): a Gaussian prior on the weights, the
 * posterior mode from the binomial penalised GLM of this folder (so the solver is a slot like every other GLM here), and the
 * posterior approximated by the Gaussian with that mean and the inverse Hessian of the negative log posterior as its
 * covariance. What the point estimate of ordinary logistic regression lacks comes with it: the uncertainty of the latent
 * function at a new input, the moderated predictive probability that is less confident far from the data (MacKay's probit
 * approximation, quadrature, or Monte Carlo over posterior draws), posterior draws of the weights, and the Laplace
 * estimate of the log evidence, which compares priors and models.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type DirectValue,
  type FittedFacts,
  type LearnData,
  type NoChannels,
  type ObservableDirectEstimator,
  observableEstimator,
  type PredictChain,
  type Verbs,
  withDefaultScore,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { encodeLabels } from '../estimator/validation.ts'
import { choInverse, cholesky, choleskyLogdet, choSolve } from '../numerics/linalg/index.ts'
import { expit, logisticNormalMean } from '../numerics/special/index.ts'
import { type Key, normal } from '../random/index.ts'
import { dict, real } from '../space/index.ts'
import {
  add,
  asTensor,
  concat,
  expandDims,
  eye,
  fromStorage,
  log,
  matmul,
  mul,
  ones,
  reshape,
  softplus,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { LATENT_PREDICT, type LatentPredictChannels, NO_FIT, type NoFitChannels } from './channels.ts'
import { linearModel } from './model.ts'
import type { LinearSolver } from './solvers.ts'

/** The hyperparameters of {@link bayesianLogistic}. */
export interface BayesianLogisticHyper {
  /** The prior variance of every weight, or one per feature (the prior is N(0, v) on each weight). */
  readonly priorVariance: number | readonly number[]
  /** The prior variance of the intercept (a broad prior, as the data fix it). */
  readonly interceptPriorVariance: number
  readonly fitIntercept: boolean
  /** The solver of the posterior mode, from the GLM solvers of the folder (default `'auto'`). */
  readonly solver: LinearSolver
  readonly maxIterations: number
}

/** The fitted parameters of {@link bayesianLogistic}: the Gaussian posterior and the evidence. */
export type BayesianLogisticParams = {
  /** The two class labels, in the order of the columns of the probabilities. */
  readonly classes: number[]
  /** The posterior mean of the weights then (with an intercept) of the intercept: `[p]`. */
  readonly mean: number[]
  readonly coef: number[]
  readonly intercept: number
  /** The posterior covariance, the inverse of `precision`: `[p][p]`. */
  readonly covariance: number[][]
  /** The Hessian of the negative log posterior at the mode: `[p][p]`. */
  readonly precision: number[][]
  /** The log likelihood of the training labels at the mode. */
  readonly logLikelihood: number
  /** The Laplace estimate of the log evidence: log p(y | X) from the Gaussian approximation of the posterior. */
  readonly logEvidence: number
  /** The prior variance of each weight (and the intercept last), as used. */
  readonly priorVariances: number[]
}

/** How `predictProba` takes the uncertainty of the latent value into account. */
export interface BayesianLogisticPredictOptions {
  /** `'probit'` (MacKay, default), `'quadrature'` (Gauss-Hermite), `'monteCarlo'` (posterior draws) or `'plugin'` (the mode alone). */
  readonly method?: 'probit' | 'quadrature' | 'monteCarlo' | 'plugin'
  /** Posterior draws for `'monteCarlo'` (default 2000). */
  readonly draws?: number
  /** The random key of the draws (default key 0). */
  readonly key?: Key
}

/** What a fitted Bayesian logistic regression offers beyond the classifier's usual verbs. */
export interface BayesianLogisticVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  /** The class probabilities `[m, 2]` (columns in the order of `classes`), moderated by the posterior's uncertainty. */
  readonly predictProba: (x: TensorLike, options?: BayesianLogisticPredictOptions) => Tensor
  /** The mean of the latent value x . w. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  /** The Gaussian that the latent value at each row has under the posterior: its mean and variance, each `[m]`. */
  readonly latentMoments: (x: TensorLike) => { readonly mean: Tensor; readonly variance: Tensor }
  /** Posterior draws of the weights (the intercept last), `[count, p]`. */
  readonly sample: (key: Key, count: number) => Tensor
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly score: (data: LearnData) => number
}

const WHO = 'bayesianLogistic'

const DEFAULTS: BayesianLogisticHyper = {
  priorVariance: 10,
  interceptPriorVariance: 100,
  fitIntercept: true,
  solver: 'auto',
  maxIterations: 200,
}

/** The design with the column of ones appended when there is an intercept. */
const designOf = (x: Tensor, fitIntercept: boolean): Tensor =>
  fitIntercept ? (concat([x, ones([x.shape[0] ?? 0, 1])], 1) as Tensor) : x

/** The negative log posterior's Hessian at weights w: Z' diag(p (1 - p)) Z + diag(precision). */
function hessianAt(z: Tensor, w: Tensor, precisions: Tensor): Tensor {
  const p = expit(matmul(z, w))
  const s = mul(p, sub(1, p))
  const weighted = mul(z, expandDims(s, 1))
  return add(
    matmul(swapaxes(z, 0, 1), weighted),
    mul(eye(precisions.shape[0] ?? 0), expandDims(precisions, 0)),
  ) as Tensor
}

/** Bayesian logistic regression on the direct observable surface. */
export type BayesianLogisticEstimator = ObservableDirectEstimator<
  BayesianLogisticHyper,
  DirectValue<BayesianLogisticParams & Json, BayesianLogisticVerbs>,
  ClassifierAnswers,
  NoFitChannels,
  LatentPredictChannels,
  NoChannels,
  NoChannels,
  BayesianLogisticPredictOptions
>

/**
 * Logistic regression with a Gaussian prior on the weights, fitted by the Laplace approximation: the mode of the
 * posterior (by the binomial GLM with the penalty `1 / (n v)`, then two Newton steps on the exact objective) and the
 * Gaussian posterior with the inverse Hessian as covariance. The probabilities it predicts are moderated by the
 * uncertainty of the latent value, so they are less extreme away from the data than the plug-in ones; the log evidence
 * is returned for choosing the prior. The labels are two classes (the second is the positive one).
 *
 * @param hyper - `priorVariance` (a number, or one per feature), `interceptPriorVariance`, `fitIntercept`, `solver`, `maxIterations`.
 * @returns The estimator.
 * @throws OmaiError with code `value` for labels that are not two classes, or a prior variance that is not positive and finite.
 * @index estimator Logistic regression with a Gaussian prior, Laplace posterior and moderated predictive.
 * @reference C. M. Bishop, Pattern Recognition and Machine Learning (2006), section 4.5.
 * @example
 * ```ts
 * import { bayesianLogistic } from 'omai-engine/linear'
 * const x = [[-2], [-1], [-0.5], [0.5], [1], [2]]
 * const f = bayesianLogistic({ priorVariance: 4 }).fit({ x, y: [0, 0, 1, 0, 1, 1] })
 * const near = f.latentMoments([[0.5]]).variance.data[0] as number
 * const far = f.latentMoments([[20]]).variance.data[0] as number
 * far > near // => true
 * ```
 */
export function bayesianLogistic(hyper: Partial<BayesianLogisticHyper> = {}): BayesianLogisticEstimator {
  checkOptions('bayesian-logistic', hyper, {
    priorVariance: 'any',
    interceptPriorVariance: 'number',
    fitIntercept: 'boolean',
    solver: ['lbfgs', 'auto', 'svd', 'qr', 'irls', 'cholesky', 'coordinate-descent', 'owlqn'],
    maxIterations: 'number',
  })
  return observableEstimator<
    BayesianLogisticHyper,
    BayesianLogisticParams & Json,
    BayesianLogisticVerbs,
    ClassifierAnswers,
    NoFitChannels,
    LatentPredictChannels,
    BayesianLogisticPredictOptions
  >({
    name: 'bayesian-logistic',
    kind: 'classifier',
    defaults: { ...DEFAULTS, ...hyper },
    channels: { fit: NO_FIT, predict: LATENT_PREDICT },
    hyperSpace: (h) =>
      dict({
        priorVariance: real(0.01, 1000, {
          default: typeof h.priorVariance === 'number' ? h.priorVariance : 10,
          label: 'prior variance',
          log: true,
        }),
      }),
    fit: (data, h) => fitLaplace(data, h),
    chain: chainOf,
    verbs: (params, _h, chain) => verbsOf(params, chain),
  })
}

function fitLaplace(data: LearnData, h: BayesianLogisticHyper): BayesianLogisticParams & Json {
  const x = asTensor(data.x) as Tensor
  if (x.shape.length !== 2) throw new OmaiError('shape', `${WHO}: x must be [n, d], got [${x.shape.join(', ')}]`)
  const [n, d] = x.shape as [number, number]
  const labels = encodeLabels(data.y ?? [], WHO, n)
  if (labels.classes.length !== 2)
    throw new OmaiError('value', `${WHO}: needs exactly two classes, got ${labels.classes.length}`)
  const codes = fromStorage(Float64Array.from(labels.codes), [n], 'float64') as Tensor
  const variances = Array.from(
    toFlat(
      concat(
        [
          typeof h.priorVariance === 'number' ? mul(ones([d]), h.priorVariance) : asTensor(h.priorVariance),
          ...(h.fitIntercept ? [asTensor([h.interceptPriorVariance])] : []),
        ],
        0,
      ),
    ),
  )
  if (variances.length !== d + (h.fitIntercept ? 1 : 0))
    throw new OmaiError('shape', `${WHO}: priorVariance needs one entry per feature (${d}), got ${variances.length}`)
  if (variances.some((v) => !(v > 0) || !Number.isFinite(v)))
    throw new OmaiError('value', `${WHO}: every prior variance must be positive and finite`)
  const z = designOf(x, h.fitIntercept)
  const precisions = asTensor(variances.map((v) => 1 / v)) as Tensor
  // The mode: the binomial GLM minimises mean NLL + alpha sum_j f_j w_j^2 / 2, which is the negative log posterior over n when alpha = 1 / n and f_j = 1 / v_j.
  const start = linearModel({
    family: 'binomial',
    fitIntercept: false,
    alpha: 1 / n,
    penaltyFactor: Array.from(toFlat(precisions)),
    solver: h.solver,
    maxIterations: h.maxIterations,
    tol: 1e-12,
  }).fit({ x: z, y: codes })
  let w = asTensor(start.params.coef) as Tensor
  // Two Newton steps on the exact objective make the mode exact whatever tolerance the solver stopped at.
  for (let step = 0; step < 2; step++) {
    const gradient = sub(matmul(swapaxes(z, 0, 1), sub(codes, expit(matmul(z, w)))), mul(precisions, w))
    w = add(w, choSolve(cholesky(hessianAt(z, w, precisions)), gradient)) as Tensor
  }
  const precision = hessianAt(z, w, precisions)
  const factor = cholesky(precision)
  const covariance = choInverse(factor)
  const eta = matmul(z, w)
  const logLikelihood = sum(sub(mul(codes, eta), softplus(eta)))
  const penalty = sum(mul(mul(precisions, mul(w, w)), 0.5))
  const logPrior = mul(sum(log(asTensor(variances))), -0.5)
  // log evidence = log p(y | w) + log p(w) + (p / 2) log(2 pi) - (1 / 2) log |A|, with log p(w) = -(p/2) log(2 pi) - sum log(v_j) / 2 - penalty.
  const logEvidence = add(sub(add(logLikelihood, logPrior), penalty), mul(choleskyLogdet(factor), -0.5))
  const wv = Array.from(toFlat(w))
  return {
    classes: [...labels.classes],
    mean: wv,
    coef: wv.slice(0, d),
    intercept: h.fitIntercept ? (wv[d] as number) : 0,
    covariance: nested(toFlat(covariance), wv.length),
    precision: nested(toFlat(precision), wv.length),
    logLikelihood: toFlat(logLikelihood)[0] as number,
    logEvidence: toFlat(logEvidence)[0] as number,
    priorVariances: variances,
  }
}

const nested = (flat: ArrayLike<number>, p: number): number[][] =>
  toArray(reshape(asTensor(Array.from(flat)), [p, p])) as number[][]

/** What the model's queries compute from: the posterior mean and covariance, ready as tensors. */
function posteriorOf(params: BayesianLogisticParams) {
  const d = params.coef.length
  const p = params.mean.length
  const hasIntercept = p === d + 1
  const mean = asTensor(params.mean) as Tensor
  const covariance = asTensor(params.covariance) as Tensor
  const sample = (key: Key, count: number): Tensor => {
    const factor = cholesky(covariance)
    return add(mean, matmul(normal(key, [count, p]), swapaxes(factor, 0, 1))) as Tensor
  }
  return { d, hasIntercept, mean, covariance, sample }
}

function chainOf(
  params: BayesianLogisticParams,
): Chain<ClassifierAnswers, LatentPredictChannels, BayesianLogisticPredictOptions> {
  const { d, hasIntercept, mean, covariance, sample } = posteriorOf(params)
  return (x, step, options = {}) => {
    const input = step('input', (): Tensor => {
      const t = asTensor(x) as Tensor
      const rows = t.shape.length === 1 ? (reshape(t, [1, -1]) as Tensor) : t
      if (rows.shape.length !== 2 || rows.shape[1] !== d)
        throw new OmaiError('shape', `${WHO}: x must be [m, ${d}], got [${t.shape.join(', ')}]`)
      return rows
    })
    const design = step('design', () => designOf(input(), hasIntercept))
    const score = step('query/score', () => matmul(design(), mean) as Tensor<'float64'>)
    const variance = step(
      'query/variance',
      () => sum(mul(matmul(design(), covariance), design()), 1) as Tensor<'float64'>,
    )
    const predicted = step('predicted', (): Tensor => {
      const q = toFlat(expit(score()) as Tensor)
      const [low, high] = params.classes as [number, number]
      return fromStorage(
        Float64Array.from(q, (v) => (v > 0.5 ? high : low)),
        [q.length],
        'float64',
      ) as Tensor
    })
    const positive = (): Tensor => {
      const method = options.method ?? 'probit'
      if (method === 'plugin') return expit(score()) as Tensor
      if (method === 'monteCarlo') {
        const draws = options.draws ?? 2000
        const w = sample(resolveKey(options, 'bayesianLogistic'), draws)
        const logits = matmul(design(), swapaxes(w, 0, 1))
        return mul(sum(expit(logits), 1), 1 / draws) as Tensor
      }
      return logisticNormalMean(score(), variance(), method) as Tensor
    }
    const proba = step('proba', (): Tensor => {
      const q = positive()
      return concat([expandDims(sub(1, q), 1), expandDims(q, 1)], 1) as Tensor
    })
    return {
      answers: { predicted, proba },
      channels: {
        'query/score': score,
        'query/contributions': step('query/contributions', () => {
          return mul(input(), asTensor(params.coef)) as Tensor<'float64'>
        }),
        'query/variance': variance,
      },
    }
  }
}

function verbsOf(
  params: BayesianLogisticParams,
  chain: (
    x: TensorLike,
    options?: BayesianLogisticPredictOptions,
  ) => PredictChain<ClassifierAnswers, LatentPredictChannels>,
): BayesianLogisticVerbs {
  const { d, sample } = posteriorOf(params)
  const base = { nFeaturesIn: d, predict: (x: TensorLike): Tensor => chain(x).answers.predicted() }
  return {
    ...base,
    predictProba: (x, options) => chain(x, options).answers.proba(),
    decisionFunction: (x) => chain(x).channels['query/score'](),
    latentMoments: (x) => {
      const query = chain(x)
      return { mean: query.channels['query/score'](), variance: query.channels['query/variance']() }
    },
    sample,
    classes: params.classes,
    score: withDefaultScore('classifier', base).score ?? ((): number => Number.NaN),
  }
}
