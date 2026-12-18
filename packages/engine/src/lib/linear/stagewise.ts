/**
 * Forward stagewise regression (Hastie, Tibshirani and Friedman, Algorithm 3.4): start at zero and, step after step, move
 * only the coefficient of the feature most correlated with the residual, and only by a small `epsilon`. The path of
 * coefficients against their L1 norm comes close to the lasso path as `epsilon` falls, which is what boosting does with
 * trees. Features should be on one scale (standardised), as the choice reads their inner products with the residual.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, observable, type RegressorAnswers } from '../learn/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  abs,
  argmax,
  diagonal,
  fromStorage,
  item,
  matmul,
  max,
  mul,
  scatter,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  take,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  observedRun,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { affineChain } from './_chains.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import type { LinearEstimator, LinearPredictChannels } from './channels.ts'
import { LINEAR_PREDICT } from './channels.ts'
import { centre, type Design, designOf, interceptFor } from './design.ts'

/** Options of {@link forwardStagewiseAlgorithm}. */
export interface StagewiseOptions {
  /** The size of one step of one coefficient (default 0.01). */
  readonly epsilon?: number
  /** Centre the columns and the target first (default true). */
  readonly fitIntercept?: boolean
}

/** The state of forward stagewise regression. */
export interface StagewiseState {
  readonly coef: Tensor
  /** The inner product of every column with the residual. */
  readonly correlations: Tensor
  /** The residual sum of squares. */
  readonly rss: number
  /** The feature moved by the last step (-1 before the first). */
  readonly feature: number
  /** No step of size `epsilon` on the most correlated feature lowers the residual sum of squares any more. */
  readonly finished: boolean
}

/** What {@link forwardStagewiseAlgorithm} writes. */
export interface StagewiseChannels {
  readonly rss: RealSteps
  readonly correlation: RealSteps
  readonly l1: RealSteps
  readonly feature: CountSteps
  readonly coefficients: TensorSteps<'float64'>
}

/**
 * The channels of {@link forwardStagewiseAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { forwardStagewiseChannels } from 'omai-engine/linear'
 * Object.keys(forwardStagewiseChannels) // => ['rss', 'correlation', 'l1', 'feature', 'coefficients']
 * ```
 */
export const forwardStagewiseChannels: ChannelTable<StagewiseChannels> = {
  rss: stepChannels.real('the residual sum of squares', 'lower'),
  correlation: stepChannels.real('the largest inner product of a column with the residual, in size', 'lower'),
  l1: stepChannels.real('the sum of the sizes of the coefficients'),
  feature: stepChannels.integer('the feature moved by this step (-1 at the start)'),
  coefficients: stepChannels.float64('the coefficients', 'coefficients'),
}

/** An entry of a vector. */
const entry = (v: Tensor, j: number): number => item(take(v, j, 0))

/**
 * Forward stagewise regression as a traced {@link Algorithm}, one `epsilon` step per step.
 *
 * @param design - Features, targets and weights.
 * @param options - The step size and the intercept.
 * @returns The algorithm.
 * @throws OmaiError `value` when `epsilon` is not positive.
 * @index algorithm Forward stagewise regression, one small coefficient step at a time.
 * @example
 * ```ts
 * import { designOf, forwardStagewiseAlgorithm } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const design = designOf({ x: [[1, 0], [0, 1], [0, 0], [0, 0]], y: [3, -1, 0, 0] }, 'demo')
 * const end = runAlgorithm(forwardStagewiseAlgorithm(design, { epsilon: 0.5, fitIntercept: false }), { maxSteps: 99 })
 * toFlat(end.state.coef) // => [3, -1]
 * ```
 */
export function forwardStagewiseAlgorithm(
  design: Design,
  options: StagewiseOptions = {},
): Algorithm<StagewiseState, keyof StagewiseChannels> {
  const epsilon = options.epsilon ?? 0.01
  const fitIntercept = options.fitIntercept ?? true
  if (!(epsilon > 0))
    throw new OmaiError('value', `forwardStagewiseAlgorithm: epsilon must be positive, got ${epsilon}`)
  const { n, d } = design.x
  if (d === 0) throw new OmaiError('shape', 'forwardStagewiseAlgorithm: there are no features')
  const c0 = centre(design, fitIntercept)
  // The inner products move by a column of the Gram matrix at each step, so the rows are read only once.
  const rows = fromStorage(c0.x as Float64Array<ArrayBuffer>, [n, d], 'float64')
  const y = fromStorage(c0.y as Float64Array<ArrayBuffer>, [n], 'float64')
  const gram = matmul(swapaxes(rows, 0, 1), rows) as Tensor
  const squares = diagonal(gram) as Tensor
  const start = matmul(swapaxes(rows, 0, 1), y) as Tensor
  const rss0 = item(sum(square(y)))
  /** The step on the most correlated feature, when it lowers the residual sum of squares. */
  const next = (correlations: Tensor): number => {
    const j = item(argmax(abs(correlations)))
    return 2 * Math.abs(entry(correlations, j)) > epsilon * entry(squares, j) * (1 + 1e-9) ? j : -1
  }
  return {
    name: 'forward-stagewise',
    config: { epsilon, fitIntercept },
    schema: channels({
      metrics: {
        rss: { description: forwardStagewiseChannels.rss.description, direction: 'lower', quantity: 'objective' },
        correlation: {
          description: forwardStagewiseChannels.correlation.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        l1: { description: forwardStagewiseChannels.l1.description },
        feature: { description: forwardStagewiseChannels.feature.description },
      },
      tensors: {
        coefficients: { role: 'param', description: forwardStagewiseChannels.coefficients.description, shape: [d] },
      },
    }),
    init: () => ({
      coef: zeros([d]) as Tensor,
      correlations: start,
      rss: rss0,
      feature: -1,
      finished: next(start) < 0,
    }),
    step: (s) => {
      const j = next(s.correlations)
      if (j < 0) return { ...s, finished: true }
      const correlation = entry(s.correlations, j)
      const by = epsilon * Math.sign(correlation)
      // Whole steps of epsilon, without the rounding of repeated sums.
      const moved = Math.round((entry(s.coef, j) + by) / epsilon) * epsilon
      const coef = scatter(s.coef, [[j]], [moved]) as Tensor
      const correlations = sub(s.correlations, mul(by, take(gram, j, 0))) as Tensor
      const rss = s.rss - 2 * by * correlation + by * by * entry(squares, j)
      return { coef, correlations, rss, feature: j, finished: next(correlations) < 0 }
    },
    done: (s) => (s.finished ? 'converged' : undefined),
    reason: (_s, _t, status) =>
      status === 'converged' ? 'no step of size epsilon lowers the residual sum of squares' : undefined,
    observe: (s): ObservationOf<StagewiseChannels> => ({
      metrics: {
        rss: s.rss,
        correlation: item(max(abs(s.correlations))),
        l1: item(sum(abs(s.coef))),
        feature: s.feature,
      },
      tensors: { coefficients: { role: 'param', value: s.coef, shape: [d] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as StagewiseState,
  }
}

/** A stagewise path: the model after every step, the start included. */
export interface StagewisePath {
  /** The coefficients after each step `[steps][d]`. */
  readonly coefs: number[][]
  /** The sum of the sizes of the coefficients after each step. */
  readonly l1: number[]
  /** The intercept after each step (zero without one). */
  readonly intercepts: number[]
  /** The feature each step moved. */
  readonly features: number[]
  /** Whether the run ended because no step helped, not at `maxSteps`. */
  readonly converged: boolean
}

/**
 * The stagewise path of a dataset, run to its end or for `maxSteps` steps.
 *
 * @param data - Features, targets and weights.
 * @param options - The step size, the intercept and the most steps (default 10000).
 * @returns The path.
 * @index function The coefficient path of forward stagewise regression.
 * @example
 * ```ts
 * import { forwardStagewisePath } from 'omai-engine/linear'
 * const p = forwardStagewisePath({ x: [[1, 0], [0, 1], [0, 0], [0, 0]], y: [3, -1, 0, 0] }, { epsilon: 1, fitIntercept: false })
 * p.features // => [0, 0, 0, 1]
 * p.l1 // => [0, 1, 2, 3, 4]
 * ```
 */
export function forwardStagewisePath(
  data: LearnData,
  options: StagewiseOptions & { readonly maxSteps?: number } = {},
): StagewisePath {
  const design = designOf(data, 'forwardStagewisePath')
  const fitIntercept = options.fitIntercept ?? true
  const maxSteps = options.maxSteps ?? 10_000
  const algorithm = forwardStagewiseAlgorithm(design, options)
  const c = centre(design, fitIntercept)
  const run = observedRun(
    algorithm,
    forwardStagewiseChannels,
    { coefficients: true, feature: true, l1: true },
    { maxSteps },
  )
  const coefs = run.observed.coefficients.values.map((t) => toFlat(t))
  return {
    coefs,
    l1: toFlat(run.observed.l1.values),
    intercepts: coefs.map((coef) => (fitIntercept ? interceptFor(c, coef) : 0)),
    features: toFlat(run.observed.feature.values).slice(1),
    converged: run.state.finished,
  }
}

/** Hyperparameters of {@link forwardStagewise}. */
export interface StagewiseHyper {
  readonly epsilon: number
  /** The most steps: stopping early is the regularisation. */
  readonly maxSteps: number
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link forwardStagewise}. */
export type StagewiseParams = {
  readonly coef: number[]
  readonly intercept: number
  /** Whether no further step would have helped. */
  readonly converged: boolean
}

/** What a session of {@link forwardStagewise} records at every step. */
export interface StagewiseFitChannels {
  readonly 'solver/rss': RealSteps
  readonly 'solver/correlation': RealSteps
  readonly 'solver/l1': RealSteps
  readonly 'solver/feature': CountSteps
  readonly 'solver/coefficients': TensorSteps
}

const STAGEWISE_FIT: ChannelTable<StagewiseFitChannels> = {
  'solver/rss': forwardStagewiseChannels.rss,
  'solver/correlation': forwardStagewiseChannels.correlation,
  'solver/l1': forwardStagewiseChannels.l1,
  'solver/feature': forwardStagewiseChannels.feature,
  'solver/coefficients': stepChannels.float64('the coefficients', 'features'),
}

const STAGEWISE_DEFAULTS: StagewiseHyper = { epsilon: 0.01, maxSteps: 10_000, fitIntercept: true }

/**
 * Forward stagewise regression on the iterative base: a session adds one step of one coefficient at a time, and
 * `maxSteps` stops it early, which shrinks the coefficients much as the lasso does.
 *
 * @param hyper - `epsilon`, `maxSteps` and `fitIntercept`.
 * @returns The estimator.
 * @index estimator Forward stagewise regression, stopped early as regularisation.
 * @example
 * ```ts
 * import { forwardStagewise } from 'omai-engine/linear'
 * const f = forwardStagewise({ epsilon: 0.5, fitIntercept: false }).fit({ x: [[1, 0], [0, 1], [0, 0]], y: [3, -1, 0] })
 * f.params.coef // => [3, -1]
 * ```
 */
export function forwardStagewise(
  hyper: Partial<StagewiseHyper> = {},
): LinearEstimator<StagewiseHyper, StagewiseState, StagewiseParams, AffineVerbs, StagewiseFitChannels> {
  return observable<
    StagewiseHyper,
    StagewiseState,
    StagewiseParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    StagewiseFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'forwardStagewise',
      kind: 'regressor',
      defaults: STAGEWISE_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          epsilon: real(1e-4, Math.max(1, h.epsilon), { log: true, default: h.epsilon, label: 'step size' }),
          maxSteps: int(1, Math.max(100_000, h.maxSteps), { default: h.maxSteps }),
        }),
      algorithm: (data, h) =>
        forwardStagewiseAlgorithm(designOf(data, 'forwardStagewise'), {
          epsilon: h.epsilon,
          fitIntercept: h.fitIntercept,
        }),
      maxSteps: (h) => h.maxSteps,
      params: (s, data, h) => {
        const c = centre(designOf(data, 'forwardStagewise'), h.fitIntercept)
        const coef = toFlat(s.coef)
        return { coef, intercept: h.fitIntercept ? interceptFor(c, coef) : 0, converged: s.finished }
      },
      channels: { fit: STAGEWISE_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'forwardStagewise'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...STAGEWISE_DEFAULTS, ...hyper },
  )
}
