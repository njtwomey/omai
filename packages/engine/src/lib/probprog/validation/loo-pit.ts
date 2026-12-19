/**
 * The leave-one-out probability integral transform (LOO-PIT, Gelman et al. 2013; Vehtari, Gelman and Gabry 2017): where
 * each observation falls in the distribution the model predicts for it from all the others, computed from one fit by
 * reweighting the posterior draws with Pareto-smoothed importance sampling. A calibrated model gives values that look
 * uniform on [0, 1]; a hump means predictions that are too wide, a U predictions that are too narrow, a slope a bias.
 */

import { OmaiError } from '../../base/index.ts'
import { type Key, uniform } from '../../random/index.ts'
import {
  add,
  arange,
  asTensor,
  equal,
  exp,
  less,
  mul,
  neg,
  primalOf,
  stack,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
} from '../../tensor/index.ts'
import { importanceWeights } from './_weights.ts'

/** Options of {@link looPit}. */
export interface LooPitOptions {
  /** The relative efficiency of the draws (default 1: independent draws). */
  readonly rEff?: number
  /** A Pareto k above this flags an observation (default min(1 - 1 / log10 S, 0.7)). */
  readonly kThreshold?: number
  /**
   * For discrete observations: ties between a replicated and the observed value are broken at random with this key,
   * so that the values are uniform when the model is right. Without it a tie counts half.
   */
  readonly key?: Key
}

/** The leave-one-out PIT of each observation. */
export interface LooPit {
  /** `below` plus a share of `tied`, `[n]`. */
  readonly pit: Tensor
  /** P(y_rep < y_i | the other observations), `[n]`. */
  readonly below: Tensor
  /** P(y_rep = y_i | the other observations), `[n]`: zero for continuous data. */
  readonly tied: Tensor
  /** The Pareto k of each observation's importance weights, `[n]`: above the threshold its value is unreliable. */
  readonly paretoK: Tensor
  readonly warning: boolean
}

/** The draws of one column of a `[S, n]` matrix. */
const columnOf = (m: Tensor, i: number): Tensor => primalOf(take(m, i, 1)) as Tensor

/**
 * The leave-one-out probability integral transform of each observation, from the pointwise log-likelihoods and the
 * posterior predictive draws of one fit (ArviZ's `loo_pit`).
 *
 * @param logLik - Pointwise log-likelihoods `[draws, n]` (see `pointwiseLogLikelihood`).
 * @param replicated - Posterior predictive draws `[draws, n]`, one replication of every observation per draw.
 * @param observed - The observations `[n]`.
 * @param options - Relative efficiency, the k threshold and the key of the tie breaks.
 * @returns The values, the two masses they are made of and the Pareto k.
 * @throws OmaiError with code `shape` when the three do not agree, or `value` for fewer than 25 draws, no observations or
 *   a value that is not a finite number.
 * @concept predictive-checks
 * @index function Leave-one-out probability integral transform of each observation.
 * @example
 * ```ts
 * import { looPit } from 'omai-engine/probprog/validation'
 * import { key, normal } from 'omai-engine/random'
 * import { log } from 'omai-engine/tensor'
 * // Likelihoods that do not depend on the draw weigh every draw alike: the value is the plain share below.
 * const flat = log(normal(key(0), [100, 1], { loc: 1, scale: 0 }))
 * const reps = normal(key(1), [100, 1])
 * const pit = looPit(flat, reps, [10]).pit
 * pit.data[0] // => 1
 * ```
 */
export function looPit(
  logLik: TensorLike,
  replicated: TensorLike,
  observed: TensorLike,
  options: LooPitOptions = {},
): LooPit {
  const ll = primalOf(asTensor(logLik)) as Tensor
  const reps = primalOf(asTensor(replicated)) as Tensor
  const y = primalOf(asTensor(observed)) as Tensor
  const [S, n] = [ll.shape[0] ?? 0, ll.shape[1] ?? 0]
  if (
    ll.shape.length !== 2 ||
    reps.shape.length !== 2 ||
    reps.shape[0] !== S ||
    reps.shape[1] !== n ||
    y.shape.length !== 1 ||
    y.shape[0] !== n
  )
    throw new OmaiError('shape', 'looPit: need logLik [S, n], replicated [S, n] and observed [n]')
  if (n < 1) throw new OmaiError('value', 'looPit: need at least one observation')
  for (const [name, t] of [
    ['logLik', ll],
    ['replicated', reps],
    ['observed', y],
  ] as const)
    if (!toFlat(t).every(Number.isFinite))
      throw new OmaiError('value', `looPit: ${name} has a value that is not a finite number`)
  const threshold = options.kThreshold ?? Math.min(1 - 1 / Math.log10(S), 0.7)
  const rows = toFlat(arange(n)).map((i) => {
    const r = importanceWeights(primalOf(neg(columnOf(ll, i))) as Tensor, options.rEff)
    const w = exp(r.logWeights)
    const draws = columnOf(reps, i)
    const value = primalOf(take(y, i, 0))
    return {
      below: primalOf(sum(mul(w, less(draws, value)))),
      tied: primalOf(sum(mul(w, equal(draws, value)))),
      k: r.paretoK,
    }
  })
  const below = primalOf(
    stack(
      rows.map((r) => r.below),
      0,
    ),
  )
  const tied = primalOf(
    stack(
      rows.map((r) => r.tied),
      0,
    ),
  )
  const share = options.key === undefined ? 0.5 : uniform(options.key, [n])
  const paretoK = tensor(rows.map((r) => r.k))
  return {
    pit: primalOf(add(below, mul(tied, share))),
    below,
    tied,
    paretoK,
    warning: toFlat(paretoK).some((k) => k > threshold),
  }
}
