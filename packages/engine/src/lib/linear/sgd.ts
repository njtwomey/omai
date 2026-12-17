/**
 * Linear regression by stochastic gradient descent (scikit-learn's `SGDRegressor`): one example at a time in a random
 * order, a squared, Huber or epsilon-insensitive loss, an L2, L1 or elastic-net penalty (the L1 part by the cumulative
 * penalty of Tsuruoka, Tsujii and Ananiadou, which gives exact zeros) and a constant, inverse-scaling or "optimal"
 * learning rate. A step of the algorithm is a pass over the data, so a session shows the model after each epoch.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, matrixView, observable, type RegressorAnswers, targetVector } from '../learn/index.ts'
import { foldIn, permutation } from '../random/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { arange, toFlat, zeros } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { affineChain } from './_chains.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
  SGD_FIT,
  type SgdFitChannels,
} from './channels.ts'

/** The losses of {@link sgdRegressor}. */
export type SgdLoss = 'squared' | 'huber' | 'epsilon'

/** The penalties of {@link sgdRegressor}. */
export type SgdPenalty = 'none' | 'l2' | 'l1' | 'elasticnet'

/** The learning-rate schedules of {@link sgdRegressor}. */
export type SgdSchedule = 'constant' | 'invscaling' | 'optimal'

/** How {@link sgdRegressor} applies the L1 part: the cumulative penalty (exact zeros) or the plain subgradient. */
export type SgdL1 = 'cumulative' | 'subgradient'

/** Options of {@link sgdAlgorithm}. */
export interface SgdOptions {
  readonly loss?: SgdLoss
  readonly penalty?: SgdPenalty
  /** The penalty strength (default 1e-4). */
  readonly alpha?: number
  /** The L1 share of the elastic net (default 0.15). */
  readonly l1Ratio?: number
  readonly learningRate?: SgdSchedule
  /** The initial learning rate of the constant and inverse-scaling schedules (default 0.01). */
  readonly eta0?: number
  /** The exponent of the inverse-scaling schedule (default 0.25). */
  readonly powerT?: number
  /** The threshold of the Huber loss and the half-width of the epsilon-insensitive tube (default 0.1). */
  readonly epsilon?: number
  readonly fitIntercept?: boolean
  readonly shuffle?: boolean
  /** Stop when the epoch loss has not improved by more than this for `nIterNoChange` epochs (default 1e-3; 0 never stops). */
  readonly tol?: number
  readonly nIterNoChange?: number
  /** Report the running mean of every example's iterate (scikit-learn's `average=True`; default false). */
  readonly average?: boolean
  /** The L1 step (default `'cumulative'`; `'subgradient'` adds `eta alpha l1Ratio sign(w)` and never truncates). */
  readonly l1?: SgdL1
}

/** The state of {@link sgdAlgorithm}: the model after a number of epochs. */
export type SgdState = {
  readonly coef: number[]
  readonly intercept: number
  /** Examples seen (the learning rate's clock). */
  readonly t: number
  readonly epoch: number
  /** The mean loss of the last epoch, over the examples as they were met. */
  readonly loss: number
  readonly best: number
  readonly sinceBest: number
  /** The cumulative L1 penalty that could have been applied, and what each coefficient has received. */
  readonly cumulative: number
  readonly applied: number[]
  /** The largest change of a coefficient or the intercept over the last epoch (absent before the first). */
  readonly change?: number
  /** With `average`, the mean of the iterates after every example so far: the model the estimator reports. */
  readonly averaged?: { readonly coef: number[]; readonly intercept: number }
}

/**
 * The learning rate of a schedule after `t` examples (`t` counted from 1): `eta0` (constant), `eta0 / t^powerT`
 * (inverse scaling) or `1 / (alpha (t0 + t))` (the "optimal" schedule, with `t0` from the heuristic of Bottou, as
 * scikit-learn).
 *
 * @param schedule - The schedule.
 * @param t - The example count, from 1.
 * @param o - `eta0`, `powerT`, `alpha` and `t0` (for the optimal schedule).
 * @returns The learning rate.
 * @index function Learning rate of an SGD schedule after t examples.
 * @example
 * ```ts
 * import { sgdLearningRate } from 'omai-engine/linear'
 * sgdLearningRate('constant', 5, { eta0: 0.1, powerT: 0.25, alpha: 1e-4, t0: 1 }) // => 0.1
 * sgdLearningRate('invscaling', 16, { eta0: 0.1, powerT: 0.5, alpha: 1e-4, t0: 1 }) // => 0.025
 * ```
 */
export function sgdLearningRate(
  schedule: SgdSchedule,
  t: number,
  o: { readonly eta0: number; readonly powerT: number; readonly alpha: number; readonly t0: number },
): number {
  if (schedule === 'constant') return o.eta0
  if (schedule === 'invscaling') return o.eta0 / t ** o.powerT
  return 1 / (o.alpha * (o.t0 + t))
}

/** The derivative of the loss in the prediction, for the residual `r = prediction - target`. */
function lossGradient(loss: SgdLoss, r: number, epsilon: number): number {
  if (loss === 'squared') return r
  if (loss === 'huber') return Math.abs(r) <= epsilon ? r : epsilon * Math.sign(r)
  return Math.abs(r) > epsilon ? Math.sign(r) : 0
}

/** The loss at the residual `r` (squared: half the square, as scikit-learn's `squared_error`). */
function lossValue(loss: SgdLoss, r: number, epsilon: number): number {
  const a = Math.abs(r)
  if (loss === 'squared') return 0.5 * r * r
  if (loss === 'huber') return a <= epsilon ? 0.5 * r * r : epsilon * (a - 0.5 * epsilon)
  return Math.max(0, a - epsilon)
}

/** What {@link sgdAlgorithm} writes. */
export interface SgdChannels {
  readonly loss: RealSteps
  readonly change: RealSteps
  readonly nonzero: CountSteps
  readonly coefficients: TensorSteps<'float64'>
}

/**
 * The channels of {@link sgdAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { sgdChannels } from 'omai-engine/linear'
 * Object.keys(sgdChannels) // => ['loss', 'change', 'nonzero', 'coefficients']
 * ```
 */
export const sgdChannels: ChannelTable<SgdChannels> = {
  loss: stepChannels.real('the mean loss over the epoch', 'lower'),
  change: stepChannels.real('the largest change of a coefficient or the intercept over the epoch', 'lower'),
  nonzero: stepChannels.integer('coefficients that are not zero'),
  coefficients: stepChannels.float64('the slopes', 'coefficients'),
}

/**
 * Stochastic gradient descent for a linear model as a traced algorithm, one epoch per step: each example moves the
 * weights against the loss gradient at the schedule's learning rate, the L2 part of the penalty shrinks them
 * multiplicatively and the L1 part by the cumulative truncated penalty. It logs the epoch `loss`, the number of
 * `nonzero` coefficients and the tensor `coefficients`.
 *
 * @param x - The features.
 * @param y - The targets.
 * @param options - Loss, penalty, schedule and stopping rule.
 * @returns The algorithm.
 * @throws OmaiError `value` for a negative penalty, a non-positive `eta0` or an L1 share outside [0, 1].
 * @reference L. Bottou, Stochastic gradient descent tricks (2012); Y. Tsuruoka, J. Tsujii and S. Ananiadou, Stochastic
 * gradient descent training for L1-regularized log-linear models with cumulative penalty, ACL (2009).
 * @example
 * ```ts
 * import { matrixView, targetVector } from 'omai-engine/learn'
 * import { sgdAlgorithm } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = matrixView([[0], [1], [2], [3]], 'demo')
 * const y = targetVector([1, 3, 5, 7], 'demo', 4)
 * const s = runAlgorithm(sgdAlgorithm(x, y, { penalty: 'none', eta0: 0.05, tol: 0 }), { maxSteps: 300, key: key(0) }).state
 * Math.round(s.coef[0] ?? 0) // => 2
 * ```
 */
export function sgdAlgorithm(
  x: ReturnType<typeof matrixView>,
  y: ArrayLike<number>,
  options: SgdOptions = {},
): Algorithm<SgdState, keyof SgdChannels> {
  const loss = options.loss ?? 'squared'
  const penalty = options.penalty ?? 'l2'
  const alpha = options.alpha ?? 1e-4
  const l1Ratio = penalty === 'l1' ? 1 : penalty === 'l2' ? 0 : (options.l1Ratio ?? 0.15)
  const schedule = options.learningRate ?? 'invscaling'
  const eta0 = options.eta0 ?? 0.01
  const powerT = options.powerT ?? 0.25
  const epsilon = options.epsilon ?? 0.1
  const fitIntercept = options.fitIntercept ?? true
  const shuffle = options.shuffle ?? true
  const tol = options.tol ?? 1e-3
  const patience = options.nIterNoChange ?? 5
  const average = options.average ?? false
  const subgradient = options.l1 === 'subgradient'
  const { n, d } = x
  const lambda = penalty === 'none' ? 0 : alpha
  if (!(alpha >= 0) || !(eta0 > 0) || !(l1Ratio >= 0 && l1Ratio <= 1))
    throw new OmaiError('value', 'sgdAlgorithm: alpha must be >= 0, eta0 > 0 and l1Ratio in [0, 1]')
  // Bottou's heuristic for the start of the "optimal" schedule, as scikit-learn.
  const typical = Math.sqrt(1 / Math.sqrt(Math.max(alpha, 1e-300)))
  const initialEta = typical / Math.max(1, lossGradient(loss, -typical - 1, epsilon))
  const t0 = 1 / (initialEta * Math.max(alpha, 1e-300))
  return {
    name: 'sgd-regressor',
    config: {
      loss,
      penalty,
      alpha,
      l1Ratio,
      schedule,
      eta0,
      powerT,
      epsilon,
      tol,
      fitIntercept,
      average,
      l1: subgradient ? 'subgradient' : 'cumulative',
    },
    schema: channels({
      metrics: {
        loss: { description: sgdChannels.loss.description, direction: 'lower', quantity: 'objective' },
        change: {
          description: sgdChannels.change.description,
          direction: 'lower',
          quantity: 'change',
        },
        nonzero: { description: sgdChannels.nonzero.description },
      },
      tensors: { coefficients: { role: 'param', description: sgdChannels.coefficients.description, shape: [d] } },
    }),
    init: () => ({
      coef: Array.from(toFlat(zeros([d]))),
      intercept: 0,
      t: 0,
      epoch: 0,
      loss: Number.POSITIVE_INFINITY,
      best: Number.POSITIVE_INFINITY,
      sinceBest: 0,
      cumulative: 0,
      applied: Array.from(toFlat(zeros([d]))),
      ...(average ? { averaged: { coef: Array.from(toFlat(zeros([d]))), intercept: 0 } } : {}),
    }),
    step: (s, ctx) => {
      const w = Float64Array.from(s.coef)
      let b = s.intercept
      const applied = Float64Array.from(s.applied)
      let cumulative = s.cumulative
      const mean = s.averaged === undefined ? undefined : Float64Array.from(s.averaged.coef)
      let meanIntercept = s.averaged?.intercept ?? 0
      let t = s.t
      let total = 0
      const order = shuffle ? toFlat(permutation(foldIn(ctx.key, s.epoch), n)) : toFlat(arange(n))
      for (const i of order) {
        t++
        const eta = sgdLearningRate(schedule, t, { eta0, powerT, alpha, t0 })
        let p = b
        for (let j = 0; j < d; j++) p += (w[j] ?? 0) * (x.data[i * d + j] ?? 0)
        const r = p - (y[i] ?? 0)
        total += lossValue(loss, r, epsilon)
        const g = lossGradient(loss, r, epsilon)
        // L2: multiplicative shrinkage; the gradient step; the intercept is not penalised.
        const shrink = Math.max(0, 1 - (1 - l1Ratio) * eta * lambda)
        const push = subgradient ? eta * lambda * l1Ratio : 0
        for (let j = 0; j < d; j++)
          w[j] = (w[j] ?? 0) * shrink - eta * g * (x.data[i * d + j] ?? 0) - push * Math.sign(w[j] ?? 0)
        if (fitIntercept) b -= eta * g
        if (!subgradient && l1Ratio > 0 && lambda > 0) {
          // The cumulative L1 penalty: move each weight toward 0 by what it is owed, never past 0.
          cumulative += l1Ratio * eta * lambda
          for (let j = 0; j < d; j++) {
            const z = w[j] ?? 0
            if (z > 0) w[j] = Math.max(0, z - (cumulative + (applied[j] ?? 0)))
            else if (z < 0) w[j] = Math.min(0, z + (cumulative - (applied[j] ?? 0)))
            applied[j] = (applied[j] ?? 0) + ((w[j] ?? 0) - z)
          }
        }
        if (mean !== undefined) {
          for (let j = 0; j < d; j++) mean[j] = (mean[j] ?? 0) + ((w[j] ?? 0) - (mean[j] ?? 0)) / t
          meanIntercept += (b - meanIntercept) / t
        }
      }
      const loss1 = total / n
      const improved = loss1 < s.best - tol
      let change = Math.abs(b - s.intercept)
      for (let j = 0; j < d; j++) change = Math.max(change, Math.abs((w[j] ?? 0) - (s.coef[j] ?? 0)))
      return {
        change,
        coef: Array.from(w),
        intercept: b,
        t,
        epoch: s.epoch + 1,
        loss: loss1,
        best: improved ? loss1 : Math.min(s.best, loss1),
        sinceBest: improved ? 0 : s.sinceBest + 1,
        cumulative,
        applied: Array.from(applied),
        ...(mean === undefined ? {} : { averaged: { coef: Array.from(mean), intercept: meanIntercept } }),
      }
    },
    // The loss starts at infinity (not measured yet); a loss that is NaN or infinite after an epoch is a divergence, not a plateau.
    done: (s) =>
      (s.epoch > 0 ? divergedIfNotFinite(s.loss) : undefined) ??
      (tol > 0 && s.sinceBest >= patience ? 'converged' : undefined),
    reason: (_s, _t, status) =>
      status === 'converged' ? `the loss did not improve by tol in ${patience} epochs` : undefined,
    observe: (s): ObservationOf<SgdChannels> => ({
      metrics: {
        ...(Number.isFinite(s.loss) ? { loss: s.loss } : {}),
        ...(s.change === undefined || !Number.isFinite(s.change) ? {} : { change: s.change }),
        nonzero: (s.averaged ?? s).coef.filter((v) => v !== 0).length,
      },
      tensors: { coefficients: { role: 'param', value: (s.averaged ?? s).coef, shape: [d] } },
    }),
    serialise: (s) =>
      stateToJson({ ...s, loss: Number.isFinite(s.loss) ? s.loss : -1, best: Number.isFinite(s.best) ? s.best : -1 }),
    deserialise: (j) => {
      const s = stateFromJson(j) as SgdState
      return {
        ...s,
        loss: s.loss < 0 ? Number.POSITIVE_INFINITY : s.loss,
        best: s.best < 0 ? Number.POSITIVE_INFINITY : s.best,
      }
    },
  }
}

/** The hyperparameters of {@link sgdRegressor}. */
export interface SgdHyper {
  readonly loss: SgdLoss
  readonly penalty: SgdPenalty
  readonly alpha: number
  readonly l1Ratio: number
  readonly learningRate: SgdSchedule
  readonly eta0: number
  readonly powerT: number
  readonly epsilon: number
  /** The most epochs (default 1000). */
  readonly epochs: number
  readonly tol: number
  readonly nIterNoChange: number
  readonly fitIntercept: boolean
  readonly shuffle: boolean
  /** Report the mean of the iterates. */
  readonly average: boolean
  readonly l1: SgdL1
}

/** The fitted parameters of {@link sgdRegressor}. */
export type SgdParams = {
  readonly coef: number[]
  readonly intercept: number
  /** Epochs run. */
  readonly epochs: number
  /** The mean loss of the last epoch. */
  readonly loss: number
  readonly converged: boolean
}

const SGD_DEFAULTS: SgdHyper = {
  loss: 'squared',
  penalty: 'l2',
  alpha: 1e-4,
  l1Ratio: 0.15,
  learningRate: 'invscaling',
  eta0: 0.01,
  powerT: 0.25,
  epsilon: 0.1,
  epochs: 1000,
  tol: 1e-3,
  nIterNoChange: 5,
  fitIntercept: true,
  shuffle: true,
  average: false,
  l1: 'cumulative',
}

/**
 * The stochastic-gradient linear regressor (scikit-learn's `SGDRegressor`): a squared, Huber or epsilon-insensitive
 * loss with an L2, L1 or elastic-net penalty, trained one example at a time. A session adds one epoch per step
 * (`solver/loss`, `solver/nonzero`, `solver/coefficients`), so a figure can scrub the epochs. Scale the features first:
 * the schedules assume features of order one.
 *
 * @param hyper - `loss`, `penalty`, `alpha`, `l1Ratio`, `learningRate`, `eta0`, `powerT`, `epsilon`, `epochs`, `tol`,
 * `nIterNoChange`, `fitIntercept`, `shuffle`, `average` and `l1`.
 * @returns The estimator (`fit(data, { key })` draws the example order from the key).
 * @index estimator Linear regression by stochastic gradient descent, epoch per step.
 * @example
 * ```ts
 * import { sgdRegressor } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3]]
 * const f = sgdRegressor({ penalty: 'none', eta0: 0.05, tol: 0, epochs: 300 }).fit({ x, y: [1, 3, 5, 7] }, { key: key(0) })
 * Math.round(f.params.coef[0] ?? 0) // => 2
 * ```
 */
export function sgdRegressor(
  hyper: Partial<SgdHyper> = {},
): LinearEstimator<SgdHyper, SgdState, SgdParams, AffineVerbs, SgdFitChannels> {
  return observable<
    SgdHyper,
    SgdState,
    SgdParams,
    AffineVerbs,
    never,
    RegressorAnswers,
    SgdFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'sgd-regressor',
      kind: 'regressor',
      defaults: SGD_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          loss: choice<SgdLoss>(['squared', 'huber', 'epsilon'], { default: h.loss }),
          penalty: choice<SgdPenalty>(['none', 'l2', 'l1', 'elasticnet'], { default: h.penalty }),
          alpha: real(1e-6, Math.max(1, h.alpha), { log: true, default: h.alpha }),
        }),
      algorithm: (data: LearnData, h) => {
        const x = matrixView(data.x, 'sgdRegressor')
        return sgdAlgorithm(x, targetVector(data.y ?? [], 'sgdRegressor', x.n), h)
      },
      maxSteps: (h) => h.epochs,
      params: (s, _data, h) => ({
        coef: (s.averaged ?? s).coef,
        intercept: (s.averaged ?? s).intercept,
        epochs: s.epoch,
        loss: s.loss,
        converged: h.tol > 0 && s.sinceBest >= h.nIterNoChange,
      }),
      channels: { fit: SGD_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'sgdRegressor'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...SGD_DEFAULTS, ...hyper },
  )
}
