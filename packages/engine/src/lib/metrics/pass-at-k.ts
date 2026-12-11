/**
 * Pass@k for code and reasoning benchmarks (Chen et al. 2021): the chance that at least one of k samples passes. From n
 * samples of which c passed, `passAtK` is the unbiased estimate 1 - C(n - c, k) / C(n, k); for a problem whose samples
 * pass with probability p, `passAtKExact` is the true value 1 - (1 - p)^k that the estimate is unbiased for.
 */
import { OmaiError } from '../base/index.ts'
import { lbinom } from '../numerics/special/index.ts'
import {
  asTensor,
  exp,
  expm1,
  less,
  log1p,
  minimum,
  mul,
  neg,
  sub,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'

/**
 * The unbiased estimate of pass@k from n samples of which c passed: 1 - C(n - c, k) / C(n, k), the chance that k samples
 * drawn without replacement from the n include at least one that passed. Computed from log-binomials, so n can be in the
 * thousands. Broadcasts over `c` and `k`: a vector of budgets `k` gives the whole curve at once.
 *
 * @param n - Samples drawn per problem (a positive integer).
 * @param c - Samples that passed, 0 to n (a number or a tensor, one per problem).
 * @param k - The budget, 1 to n (a number or a tensor).
 * @returns The estimate, with the broadcast shape of `c` and `k`.
 * @throws OmaiError with code `value` for an `n` that is not a positive integer, a `c` outside 0 to n or a `k` outside 1 to n.
 * @concept code-generation-evaluation
 * @index function Unbiased pass@k estimate from n samples of which c passed, over a vector of k.
 * @reference Chen et al. (2021), Evaluating large language models trained on code.
 * @example
 * ```ts
 * import { passAtK } from 'omai-engine/metrics'
 * import { toFlat } from 'omai-engine/tensor'
 * // Three of ten samples passed: one draw passes 3 times in 10, and five draws miss only if all five are among the seven failures.
 * toFlat(passAtK(10, 3, [1, 5])) // => [0.3, 0.9166666666666666]
 * ```
 */
export function passAtK(n: number, c: TensorLike, k: TensorLike): Value {
  if (!Number.isInteger(n) || n < 1) throw new OmaiError('value', `passAtK: n must be a positive integer, got ${n}`)
  const passed = asTensor(c)
  const budget = asTensor(k)
  for (const v of toFlat(passed))
    if (!Number.isInteger(v) || v < 0 || v > n)
      throw new OmaiError('value', `passAtK: c must be an integer from 0 to ${n}, got ${v}`)
  for (const v of toFlat(budget))
    if (!Number.isInteger(v) || v < 1 || v > n)
      throw new OmaiError('value', `passAtK: k must be an integer from 1 to ${n}, got ${v}`)
  const failures = sub(n, passed)
  const impossible = less(failures, budget)
  // Where fewer than k samples failed, every draw of k contains a pass; keep the log-binomial in range there.
  const safe = minimum(budget, failures)
  const miss = where(impossible, 0, exp(sub(lbinom(failures, safe), lbinom(n, budget))))
  return sub(1, miss)
}

/**
 * The true pass@k of a problem whose samples pass independently with probability p: 1 - (1 - p)^k, computed with
 * `expm1` and `log1p` so that a small p keeps its digits. Broadcasts over `p` and `k`.
 *
 * @param p - The chance that one sample passes, in [0, 1] (a number or a tensor).
 * @param k - The budget, a non-negative number (a number or a tensor).
 * @returns The chance that at least one of k samples passes.
 * @throws OmaiError with code `value` for a `p` outside [0, 1] or a negative `k`.
 * @concept code-generation-evaluation
 * @index function True pass@k of a problem with pass probability p: 1 - (1 - p)^k.
 * @example
 * ```ts
 * import { passAtKExact } from 'omai-engine/metrics'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(passAtKExact(0.3, [1, 2])) // => [0.3, 0.51]
 * ```
 */
export function passAtKExact(p: TensorLike, k: TensorLike): Value {
  const prob = asTensor(p)
  const budget = asTensor(k)
  for (const v of toFlat(prob))
    if (!(v >= 0 && v <= 1)) throw new OmaiError('value', `passAtKExact: p must be in [0, 1], got ${v}`)
  for (const v of toFlat(budget))
    if (!(v >= 0)) throw new OmaiError('value', `passAtKExact: k must be non-negative, got ${v}`)
  return where(less(budget, 1e-300), 0, neg(expm1(mul(budget, log1p(neg(prob))))))
}
