/**
 * Decoding of a sequence in parallel by unmasking: a decoder (MaskGIT, absorbing-state discrete diffusion) starts from
 * a fully masked sequence and reveals some positions each round, as many as the schedule says. `maskSchedule` gives the
 * schedule as the number of positions still masked after each round.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  cast,
  ceil,
  clip,
  cos,
  div,
  maximum,
  min,
  mul,
  pow,
  reshape,
  sub,
  tensor,
  toFlat,
  tri,
  type Value,
  where,
} from '../../tensor/index.ts'

/**
 * How the share of positions still masked falls with the share decoded so far, gamma(r) for r in [0, 1], with
 * gamma(0) = 1 and gamma(1) = 0: 'cosine' cos(pi r / 2) (MaskGIT's default), 'linear' 1 - r, 'square' 1 - r^2, 'cube'
 * 1 - r^3, or a function.
 */
export type MaskFraction = 'cosine' | 'linear' | 'square' | 'cube' | ((r: number) => number)

/**
 * The number of positions still masked after each round of a parallel decoder: ceil(gamma(t / T) n) after round t of T,
 * made to fall by at least one every round (when T is at most n) and to end at zero, so every round reveals something
 * and the last reveals the rest. With more rounds than positions it only never rises.
 *
 * @param schedule - gamma, by name or as a function of the decoded share.
 * @param n - The number of positions.
 * @param rounds - The number of rounds T.
 * @returns The masked count after each round, an int32 tensor `[T]` ending in 0.
 * @throws OmaiError with code `value` unless `n` and `rounds` are positive integers.
 * @concept parallel-decoding
 * @index function Masked positions left after each round of a MaskGIT-style parallel decoder.
 * @example
 * ```ts
 * import { maskSchedule } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(maskSchedule('linear', 10, 5)) // => [8, 6, 4, 2, 0]
 * toArray(maskSchedule('cosine', 16, 4)) // => [15, 12, 7, 0]
 * ```
 */
export function maskSchedule(schedule: MaskFraction, n: number, rounds: number): Value {
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(rounds) || rounds < 1)
    throw new OmaiError('value', `maskSchedule: need positive integers, got n = ${n} and rounds = ${rounds}`)
  const k = arange(1, rounds + 1)
  const r = div(k, rounds)
  const gamma =
    typeof schedule === 'function'
      ? tensor(toFlat(r).map(schedule))
      : schedule === 'cosine'
        ? cos(mul(r, Math.PI / 2))
        : schedule === 'linear'
          ? sub(1, r)
          : schedule === 'square'
            ? sub(1, pow(r, 2))
            : schedule === 'cube'
              ? sub(1, pow(r, 3))
              : (() => {
                  throw new OmaiError('value', `maskSchedule: unknown schedule ${String(schedule)}`)
                })()
  // Targets as counts (the epsilon keeps cos(pi / 2) = 6e-17 from rounding up to one).
  const target = clip(ceil(sub(mul(gamma, n), 1e-9)), 0, n)
  // m_t = max(d (T - t), min(m_{t-1} - d, target_t)) with d = 1 when every round can reveal one. With u_t = m_t + d t
  // this is u_t = max(d T, min(u_{t-1}, target_t + d t)), a running minimum: the minimum over the rounds up to t.
  const d = rounds <= n ? 1 : 0
  const shifted = reshape(add(target, mul(k, d)), [1, rounds])
  const upTo = min(where(tri(rounds), shifted, n), 1)
  return cast(sub(maximum(upTo, d * rounds), mul(k, d)), 'int32')
}
