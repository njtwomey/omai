/**
 * The calibration of one row's precision to a perplexity, the step inside SNE and t-SNE, as an algorithm to watch: a
 * bisection on `beta = 1 / (2 sigma^2)` until the entropy of the neighbour probabilities is the logarithm of the
 * perplexity (`conditionalProbabilities` does the same for every row at once).
 *
 * @index algorithm Bisection of a t-SNE row precision to a target perplexity.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  equal,
  exp,
  item,
  mul,
  sum,
  type Tensor,
  type TensorLike,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

/** Where the bisection stands. */
export interface PerplexityState {
  /** The precision `1 / (2 sigma^2)` the probabilities are taken at. */
  readonly beta: number
  /** The bounds found so far, null while a side is still open. */
  readonly lower: number | null
  readonly upper: number | null
  /** The neighbour probabilities at `beta` `[m]`. */
  readonly p: Tensor
  /** The entropy of `p` in bits. */
  readonly entropy: number
}

/** What {@link perplexityCalibrationAlgorithm} writes. */
export type PerplexityChannels = {
  beta: RealSteps
  entropy: RealSteps
  error: RealSteps
  probabilities: TensorSteps
}

/** The channels of {@link perplexityCalibrationAlgorithm}, for `observedRun`. */
export const perplexityCalibrationChannels: ChannelTable<PerplexityChannels> = {
  beta: stepChannels.real('the precision 1 / (2 sigma^2)'),
  entropy: stepChannels.real('the entropy of the neighbour probabilities, in bits'),
  error: stepChannels.real('the distance of the entropy from log2 of the perplexity', 'lower'),
  probabilities: stepChannels.float64('the neighbour probabilities', 'm'),
}

/** Options of {@link perplexityCalibrationAlgorithm}. */
export interface PerplexityOptions {
  /** The row's own column, left out of its neighbours (default -1: none). */
  readonly self?: number
  /** The bisection stops when the entropy is this close to the target, in bits (default 1e-5 / ln 2). */
  readonly tolerance?: number
}

/**
 * The bisection for one row of squared distances: each step halves the bracket on `beta` (doubling or halving while one
 * side is open) until the entropy of `p(j) proportional to exp(-beta d_j)` is `log2(perplexity)`.
 *
 * @param sqdistRow - The squared distances from a point to its candidate neighbours `[m]`.
 * @param perplexity - The effective number of neighbours to reach, below the number of candidates.
 * @param options - The row's own column and the tolerance.
 * @returns The algorithm; its state holds `beta`, the bracket, the probabilities and their entropy.
 * @throws OmaiError `value` for a perplexity outside 1 to the number of neighbours.
 * @index algorithm Bisection of a t-SNE row precision to a target perplexity.
 * @example
 * ```ts
 * import { perplexityCalibrationAlgorithm } from 'omai-engine/manifold'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(perplexityCalibrationAlgorithm([0, 1, 4, 9], 2, { self: 0 }), { maxSteps: 100 })
 * Math.round((2 ** run.state.entropy) * 1000) / 1000 // => 2
 * ```
 */
export function perplexityCalibrationAlgorithm(
  sqdistRow: TensorLike,
  perplexity: number,
  options: PerplexityOptions = {},
): Algorithm<PerplexityState, keyof PerplexityChannels> {
  const d = asTensor(sqdistRow, 'float64') as Tensor
  const m = d.shape[0] ?? 0
  const self = options.self ?? -1
  const neighbours = m - (self >= 0 && self < m ? 1 : 0)
  if (d.shape.length !== 1 || !(perplexity >= 1 && perplexity < neighbours))
    throw new OmaiError('value', `perplexityCalibrationAlgorithm: the perplexity must lie in [1, ${neighbours})`)
  const target = Math.log2(perplexity)
  const tolerance = options.tolerance ?? 1e-5 / Math.LN2
  const at = (beta: number, lower: number | null, upper: number | null): PerplexityState => {
    const weights = where(equal(arange(0, m), self), 0, exp(mul(d, -beta))) as Tensor
    const total = item(sum(weights)) || 1e-8
    const p = div(weights, total) as Tensor
    const nats = add(Math.log(total), mul(beta, sum(mul(p, d))))
    return { beta, lower, upper, p, entropy: item(nats) / Math.LN2 }
  }
  const error = (s: PerplexityState): number => Math.abs(s.entropy - target)
  return {
    name: 'perplexity-calibration',
    config: { perplexity, self, tolerance },
    schema: channels({
      metrics: {
        beta: { description: perplexityCalibrationChannels.beta.description },
        entropy: { description: perplexityCalibrationChannels.entropy.description },
        error: {
          description: perplexityCalibrationChannels.error.description,
          direction: 'lower',
          quantity: 'residual',
        },
      },
      tensors: {
        probabilities: {
          role: 'state',
          description: perplexityCalibrationChannels.probabilities.description,
          shape: ['m'],
        },
      },
    }),
    init: () => at(1, null, null),
    step: (s) => {
      // Too much entropy means too wide a neighbourhood: raise beta. Too little: lower it.
      if (s.entropy > target) return at(s.upper === null ? s.beta * 2 : (s.beta + s.upper) / 2, s.beta, s.upper)
      return at(s.lower === null ? s.beta / 2 : (s.beta + s.lower) / 2, s.lower, s.beta)
    },
    done: (s) => (error(s) <= tolerance ? 'converged' : undefined),
    reason: () => `the entropy is within ${tolerance} bits of log2 of the perplexity`,
    observe: (s): ObservationOf<PerplexityChannels> => ({
      metrics: { beta: s.beta, entropy: s.entropy, error: error(s) },
      tensors: { probabilities: { role: 'state', value: s.p } },
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as PerplexityState,
  }
}
