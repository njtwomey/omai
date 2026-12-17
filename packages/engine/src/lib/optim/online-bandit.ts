/**
 * Bandit convex optimisation: online learning in which each round shows only the loss value at the point played, not its
 * gradient. Bandit gradient descent (Flaxman, Kalai and McMahan 2005) plays a point at random distance `delta` from its
 * centre, in a direction drawn uniformly from the sphere, and turns the one loss value it sees into an unbiased
 * estimate of the gradient of the loss smoothed over the `delta`-ball; a two-point variant (Agarwal, Dekel and Xiao 2010;
 * Shamir 2017) sees the loss at both ends of the diameter and has an estimate that does not blow up as `delta` shrinks.
 * The centre then takes an online gradient step on the estimate, inside a ball shrunk by `delta` so that every point
 * played is in the decision set.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { daxpy, dnrm2, dscal } from '../numerics/linalg/index.ts'
import { normal } from '../random/index.ts'
import { fromStorage, item, type Tensor, type TensorLike, toFlat, toVector, type Value } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { vectorOf } from './_vector.ts'
import { type OnlineLoss, type OnlineRate, onlineGradientDescent } from './online.ts'
import { hindsightComparator } from './online-experts.ts'

/** Options of {@link banditGradientDescent} and {@link runBandit}. */
export interface BanditOptions {
  /** The dimension d of the decision set. */
  readonly dim: number
  /** The exploration radius delta, 0 < delta < radius: the points played are at distance delta from the centre. */
  readonly delta: number
  /** The step size eta of the gradient step on the estimates: a constant or a schedule of the round t (from 1). */
  readonly learningRate: OnlineRate
  /** The decision set is the ball of this radius about 0; the centres stay in the ball of radius (radius - delta). */
  readonly radius: number
  /** Loss values seen per round: 1 (the one-point estimate, default) or 2 (the two-point estimate). */
  readonly points?: 1 | 2
  /**
   * What the regret is measured against: a fixed point, or `'hindsight'` for the best point of the decision ball in
   * hindsight ({@link hindsightComparator}, which needs the losses to be smooth). Default none (no regret on the tape).
   */
  readonly comparator?: TensorLike | 'hindsight'
}

/** State of {@link banditGradientDescent}. */
export interface BanditState {
  /** The online gradient descent underneath: `x` is the centre of the next round. */
  readonly learner: { readonly x: Float64Array }
  readonly t: number
  /** The point played in the last round (the first centre before any round). */
  readonly play: Float64Array
  /** The gradient estimate of the last round (0 before any round). */
  readonly estimate: Float64Array
  /** The loss paid in the last round: the loss at the point played, or the mean of the two values of the two-point variant. */
  readonly loss: number
  readonly cumulativeLoss: number
  readonly comparatorLoss: number
  /** The comparator, when there is one. */
  readonly comparator?: Float64Array
}

/** What {@link banditGradientDescent} writes. */
export interface BanditGradientDescentChannels {
  readonly loss: RealSteps
  readonly cumulativeLoss: RealSteps
  readonly regret: RealSteps
  readonly play: TensorSteps<'float64'>
  readonly centre: TensorSteps<'float64'>
  readonly estimate: TensorSteps<'float64'>
}

/**
 * The channels of {@link banditGradientDescent}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { banditGradientDescentChannels } from 'omai-engine/optim'
 * Object.keys(banditGradientDescentChannels).length // => 6
 * ```
 */
export const banditGradientDescentChannels: ChannelTable<BanditGradientDescentChannels> = {
  loss: stepChannels.real('loss paid in the round', 'lower'),
  cumulativeLoss: stepChannels.real('sum of the losses paid so far', 'lower'),
  regret: stepChannels.real('cumulative loss paid minus the comparator loss', 'lower'),
  play: stepChannels.float64('the point played', 'd'),
  centre: stepChannels.float64('the centre of the next round', 'd'),
  estimate: stepChannels.float64('the gradient estimate of the round', 'd'),
}

const SCHEMA = channels({
  metrics: {
    loss: { description: banditGradientDescentChannels.loss.description, direction: 'lower' },
    cumulativeLoss: { description: banditGradientDescentChannels.cumulativeLoss.description, direction: 'lower' },
    regret: { description: banditGradientDescentChannels.regret.description, direction: 'lower' },
  },
  tensors: {
    play: { role: 'param', description: banditGradientDescentChannels.play.description, shape: ['d'] },
    centre: { role: 'state', description: banditGradientDescentChannels.centre.description, shape: ['d'] },
    estimate: { role: 'grad', description: banditGradientDescentChannels.estimate.description, shape: ['d'] },
  },
})

const pointOf = (x: Float64Array): Value => fromStorage(Float64Array.from(x), [x.length], 'float64')

/**
 * Bandit gradient descent as a traced algorithm, one round per step: with the centre `x_t` and a direction `u_t` uniform
 * on the unit sphere (drawn from the step's key), play `y_t = x_t + delta u_t`, see the loss value `f_t(y_t)` and nothing
 * else, form the estimate `(d / delta) f_t(y_t) u_t` (one point), or `(d / (2 delta)) (f_t(x_t + delta u_t) - f_t(x_t - delta u_t)) u_t`
 * (two points, paying the mean of the two values), and step `x_(t+1) = P(x_t - eta_t g_t)` onto the ball of radius
 * `radius - delta` with the engine's {@link onlineGradientDescent}. The estimate is an unbiased gradient of the loss
 * averaged over the `delta`-ball about `x_t`. The regret against the best fixed point is `O(T^(3/4))` for bounded
 * convex losses with a tuned `delta` and step (Flaxman et al. 2005). Losses are called only for their values.
 *
 * @param losses - The loss of each round, a function of the point played (only its value is used).
 * @param options - Dimension, exploration radius, step size, radius of the decision ball, points and comparator.
 * @returns The algorithm; run it with {@link runBandit} or `runAlgorithm` (key it for reproducible directions).
 * @throws OmaiError with code `value` unless `0 < delta < radius`, `dim` is a positive integer and `points` is 1 or 2, and
 *   `shape` for a comparator that is not a vector of the dimension.
 * @reference A. D. Flaxman, A. T. Kalai and H. B. McMahan, Online convex optimization in the bandit setting: gradient
 *   descent without a gradient, SODA (2005); O. Shamir, An optimal algorithm for bandit and zero-order convex
 *   optimization with two-point feedback, JMLR (2017).
 * @concept online-learning
 * @index algorithm Bandit gradient descent: online learning from loss values alone.
 * @example
 * ```ts
 * import { banditGradientDescent } from 'omai-engine/optim'
 * import { square, sum, type Value } from 'omai-engine/tensor'
 * const options = { dim: 2, delta: 0.2, learningRate: 0.05, radius: 1 }
 * const algorithm = banditGradientDescent([(x: Value) => sum(square(x))], options)
 * algorithm.name // => 'banditGradientDescent'
 * ```
 */
export function banditGradientDescent(
  losses: readonly OnlineLoss[],
  options: BanditOptions,
): Algorithm<BanditState, keyof BanditGradientDescentChannels> {
  const { dim, delta, radius } = options
  const points = options.points ?? 1
  if (!Number.isInteger(dim) || dim < 1)
    throw new OmaiError('value', `banditGradientDescent: dim must be a positive integer, got ${dim}`)
  if (!(delta > 0 && delta < radius))
    throw new OmaiError(
      'value',
      `banditGradientDescent: need 0 < delta < radius, got delta ${delta} and radius ${radius}`,
    )
  if (points !== 1 && points !== 2)
    throw new OmaiError('value', `banditGradientDescent: points must be 1 or 2, got ${points}`)
  const fixed =
    options.comparator === undefined || options.comparator === 'hindsight'
      ? undefined
      : Float64Array.from(toVector(options.comparator, 'banditGradientDescent'))
  if (fixed !== undefined && fixed.length !== dim)
    throw new OmaiError('shape', `banditGradientDescent: comparator has ${fixed.length} entries, expected ${dim}`)
  const ogd = onlineGradientDescent({ learningRate: options.learningRate, radius: radius - delta })
  return {
    name: 'banditGradientDescent',
    config: {
      dim,
      delta,
      radius,
      points,
      rounds: losses.length,
      learningRate: typeof options.learningRate === 'number' ? options.learningRate : 'schedule',
      comparator: options.comparator === undefined ? null : fixed === undefined ? 'hindsight' : 'point',
    } as Json,
    schema: SCHEMA,
    init: () => {
      const learner = ogd.init(dim)
      const comparator =
        options.comparator === 'hindsight'
          ? Float64Array.from(toFlat(hindsightComparator(losses, dim, { ball: radius }).point))
          : fixed
      return {
        learner,
        t: 0,
        play: learner.x,
        estimate: new Float64Array(dim),
        loss: 0,
        cumulativeLoss: 0,
        comparatorLoss: 0,
        ...(comparator === undefined ? {} : { comparator }),
      }
    },
    step: (state, ctx) => {
      const f = losses[state.t]
      if (f === undefined) throw new OmaiError('value', 'banditGradientDescent: no loss for this round')
      const centre = state.learner.x
      const direction = Float64Array.from(toFlat(normal(ctx.key, [dim]) as Value))
      const u = dscal(1 / (dnrm2(direction) || 1), direction)
      const play = daxpy(delta, u, centre)
      const seen = item(f(pointOf(play)))
      let estimate: Float64Array
      let paid: number
      if (points === 1) {
        estimate = dscal((dim * seen) / delta, u)
        paid = seen
      } else {
        const other = item(f(pointOf(daxpy(-delta, u, centre))))
        estimate = dscal((dim * (seen - other)) / (2 * delta), u)
        paid = (seen + other) / 2
      }
      const t = state.t + 1
      return {
        learner: ogd.update(state.learner, estimate, t),
        t,
        play,
        estimate,
        loss: paid,
        cumulativeLoss: state.cumulativeLoss + paid,
        comparatorLoss: state.comparator === undefined ? 0 : state.comparatorLoss + item(f(pointOf(state.comparator))),
        ...(state.comparator === undefined ? {} : { comparator: state.comparator }),
      }
    },
    done: (state) => (state.t >= losses.length ? 'completed' : undefined),
    reason: (state) => (state.t >= losses.length ? `all ${losses.length} rounds played` : undefined),
    observe: (state): ObservationOf<BanditGradientDescentChannels> => ({
      metrics: {
        loss: state.loss,
        cumulativeLoss: state.cumulativeLoss,
        ...(state.comparator === undefined ? {} : { regret: state.cumulativeLoss - state.comparatorLoss }),
      },
      tensors: {
        play: { role: 'param', value: state.play },
        centre: { role: 'state', value: state.learner.x },
        estimate: { role: 'grad', value: state.estimate },
      },
    }),
  }
}

/** The record of a bandit run: one row per round. */
export interface BanditResult {
  /** The centre `x_t` of each round, `[T, dim]` (the first is 0). */
  readonly centres: Tensor<'float64'>
  /** The point played, `x_t + delta u_t`, `[T, dim]` (the other end of the diameter of the two-point variant is `2 x_t - y_t`). */
  readonly plays: Tensor<'float64'>
  /** The gradient estimate of each round, `[T, dim]`. */
  readonly estimates: Tensor<'float64'>
  /** The loss paid in each round, `[T]`. */
  readonly paid: Tensor<'float64'>
  /** Regret after each round against the comparator, `[T]` (NaN without one). */
  readonly regret: Tensor<'float64'>
  readonly cumulativePaid: number
  /** The comparator's cumulative loss (0 without one). */
  readonly comparatorLoss: number
}

/** Rows of plain numbers as a `[rows, dim]` tensor. */
function stackRows(rows: readonly Float64Array[], dim: number): Tensor<'float64'> {
  const flat = new Float64Array(rows.length * dim)
  rows.forEach((row, t) => {
    flat.set(row, t * dim)
  })
  return fromStorage(flat, [rows.length, dim], 'float64')
}

/**
 * Runs {@link banditGradientDescent} over the losses and returns what the learner and the adversary did each round: the
 * centres, the points played, the gradient estimates, the losses paid and the regret against the comparator.
 *
 * @param losses - The loss of each round.
 * @param options - As {@link banditGradientDescent}, and the run options (the `key` that draws the directions).
 * @returns The record of the run.
 * @throws OmaiError as {@link banditGradientDescent}.
 * @concept online-learning
 * @index function Run bandit gradient descent: centres, plays, estimates, losses paid, regret.
 * @example
 * ```ts
 * import { runBandit } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { square, sub, sum, tensor, type Value } from 'omai-engine/tensor'
 * const target = tensor([0.5, 0])
 * const losses = Array.from({ length: 50 }, () => (x: Value) => sum(square(sub(x, target))))
 * const run = runBandit(losses, { dim: 2, delta: 0.2, learningRate: 0.02, radius: 1, key: key(1) })
 * run.plays.shape // => [50, 2]
 * run.paid.shape // => [50]
 * ```
 */
export function runBandit(
  losses: readonly OnlineLoss[],
  options: BanditOptions & Partial<Omit<RunOptions, 'maxSteps' | 'start'>>,
): BanditResult {
  const { dim, delta, learningRate, radius, points, comparator, ...run } = options
  const algorithm = banditGradientDescent(losses, {
    dim,
    delta,
    learningRate,
    radius,
    ...(points === undefined ? {} : { points }),
    ...(comparator === undefined ? {} : { comparator }),
  })
  const centres: Float64Array[] = []
  const plays: Float64Array[] = []
  const estimates: Float64Array[] = []
  const paid: number[] = []
  const regret: number[] = []
  const hasComparator = comparator !== undefined
  const recording: Algorithm<BanditState> = {
    ...algorithm,
    step: (s, ctx) => {
      centres.push(s.learner.x)
      const next = algorithm.step(s, ctx)
      plays.push(next.play)
      estimates.push(next.estimate)
      paid.push(next.loss)
      regret.push(hasComparator ? next.cumulativeLoss - next.comparatorLoss : Number.NaN)
      return next
    },
  }
  const result = runAlgorithm(recording, { ...run, maxSteps: losses.length })
  return {
    centres: stackRows(centres, dim),
    plays: stackRows(plays, dim),
    estimates: stackRows(estimates, dim),
    paid: vectorOf(paid),
    regret: vectorOf(regret),
    cumulativePaid: result.state.cumulativeLoss,
    comparatorLoss: result.state.comparatorLoss,
  }
}
