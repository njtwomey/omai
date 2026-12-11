/**
 * Adaptive computation time (Graves 2016) for a table of halting probabilities: the steps each position takes, the
 * remainder, the weight of every step and the ponder cost, differentiable in the probabilities. The layer that applies it
 * to depth is `blocks.AdaptiveDepth`.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  cumsum,
  equal,
  greaterEqual,
  less,
  logicalAnd,
  logicalOr,
  primalOf,
  sliceAxis,
  sub,
  sum,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'

/** Options of {@link adaptiveHalting}. */
export interface AdaptiveHaltingOptions {
  /** A position halts when its summed probabilities reach 1 - epsilon (default 0.01, as Graves). */
  readonly epsilon?: number
  /** The most steps any position takes (default the number of columns of the table; fewer columns are read). */
  readonly maxSteps?: number
}

/** What {@link adaptiveHalting} returns, per position (the leading axes of the table). */
export interface Halting {
  /** The steps each position takes, 1 to the table's width. */
  readonly steps: Value
  /** The weight left for the last step: 1 minus the probabilities of the steps before it. */
  readonly remainders: Value
  /** The weight of each step `[..., steps]`: the probability before the last step, the remainder at it, 0 after. Rows sum to 1. */
  readonly weights: Value
  /** The ponder cost, steps plus remainder. */
  readonly ponder: Value
}

/**
 * Adaptive computation time's bookkeeping (Graves 2016): a position halts at the first step where its halting
 * probabilities sum to 1 - epsilon, or at the last step of the table. Every step before the last has weight equal to its
 * probability, the last takes the remainder, so the weights of a position sum to one; the ponder cost N + R counts the
 * steps and the remainder, and differentiating it with respect to the probabilities pushes them up (fewer steps). The
 * weights, remainders and ponder cost are differentiable in the table; the step counts are not.
 *
 * @param h - Halting probabilities in [0, 1], `[..., maxSteps]`: the last axis is the step.
 * @param options - epsilon (0.01) and maxSteps (every column).
 * @returns Steps, remainders, step weights and ponder cost per position.
 * @throws OmaiError with code `value` for an epsilon outside [0, 1) or maxSteps outside [1, columns].
 * @concept adaptive-computation
 * @index function Adaptive computation time: steps, remainders, weights and ponder cost from halting probabilities.
 * @example
 * ```ts
 * import { adaptiveHalting } from 'omai-engine/nn'
 * import { toFlat } from 'omai-engine/tensor'
 * // The probabilities sum to 0.3 before the third step, which halts with the remaining 0.7.
 * const halting = adaptiveHalting([[0.1, 0.2, 0.9]])
 * toFlat(halting.weights) // => [0.1, 0.2, 0.7]
 * toFlat(halting.steps) // => [3]
 * toFlat(halting.ponder) // => [3.7]
 * ```
 */
export function adaptiveHalting(h: TensorLike, options: AdaptiveHaltingOptions = {}): Halting {
  const epsilon = options.epsilon ?? 0.01
  if (!(epsilon >= 0 && epsilon < 1))
    throw new OmaiError('value', `adaptiveHalting: epsilon must be in [0, 1), got ${epsilon}`)
  const table = asTensor(h)
  const columns = table.shape[table.shape.length - 1] ?? 0
  const maxSteps = options.maxSteps ?? columns
  if (!Number.isInteger(maxSteps) || maxSteps < 1 || maxSteps > columns)
    throw new OmaiError('value', `adaptiveHalting: maxSteps must be an integer in [1, ${columns}], got ${maxSteps}`)
  const probs = maxSteps === columns ? table : sliceAxis(table, -1, 0, maxSteps)
  const threshold = 1 - epsilon
  const cumulative = cumsum(probs, -1)
  const before = sub(cumulative, probs)
  // The step masks depend on the values of the probabilities only; the weights carry the derivatives.
  const running = less(primalOf(before), threshold)
  const final = logicalOr(greaterEqual(primalOf(cumulative), threshold), equal(arange(maxSteps), maxSteps - 1))
  const left = sub(1, before)
  const weights = where(running, where(final, left, probs), 0)
  const steps = sum(cast(running, 'float64'), -1)
  const remainders = sum(where(logicalAnd(running, final), left, 0), -1)
  return { steps: cast(steps, 'int32'), remainders, weights, ponder: add(steps, remainders) }
}
