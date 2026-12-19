/**
 * Two joint distributions of scipy.stats over a few variables: the multivariate hypergeometric (colours drawn without
 * replacement) and the normal-inverse-gamma, the conjugate prior of a normal with unknown mean and variance.
 */

import { LOG_2PI, OmaiError } from '../../base/index.ts'
import { lbinom, lgamma } from '../../numerics/special/index.ts'
import { foldIn, type Key, normal as normalNoise } from '../../random/index.ts'
import {
  add,
  cast,
  div,
  equal,
  full,
  greater,
  greaterEqual,
  less,
  lessEqual,
  log,
  logicalAnd,
  mul,
  promoteFloat,
  reshape,
  sliceAxis,
  sqrt,
  square,
  squeeze,
  stack,
  sub,
  sum,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { gammaSample } from '../_sampling.ts'
import { hypergeometric } from '../discrete/counts.ts'
import { type Distribution, defineDistribution, unavailable, validateParams } from '../distribution.ts'

const coordinateOf = (x: Value, i: number): Value => squeeze(sliceAxis(x, -1, i, i + 1), -1)

/**
 * The multivariate hypergeometric: the colours of `draws` balls taken without replacement from an urn holding
 * `counts[i]` balls of colour i (scipy.stats.multivariate_hypergeom).
 *
 * @param counts - Balls of each colour `[k]` (non-negative integers).
 * @param draws - Balls taken (an integer, at most the total).
 * @returns The distribution over `[k]` count vectors summing to `draws`.
 * @throws OmaiError with code `value` when `draws` exceeds the balls in the urn.
 * @concept distributions
 * @index distribution Colours drawn from an urn without replacement.
 * @example
 * ```ts
 * import { multivariateHypergeometric } from 'omai-engine/dists'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(multivariateHypergeometric([10, 20], 12).mean()) // => [4, 8]
 * ```
 */
export function multivariateHypergeometric(counts: TensorLike, draws: TensorLike): Distribution {
  const [m, n] = promoteFloat(counts, draws) as [Value, Value]
  validateParams('multivariateHypergeometric', {
    counts: [m, 'nonNegativeInteger'],
    draws: [n, 'nonNegativeInteger'],
  })
  if (m.shape.length !== 1 || n.shape.length !== 0)
    throw new OmaiError('shape', 'multivariateHypergeometric: need counts [k] and a number of draws')
  const k = m.shape[0] ?? 0
  const total = sum(m)
  const balls = toFlat(total)[0] ?? 0
  const taken = toFlat(n)[0] ?? 0
  if (taken > balls) throw new OmaiError('value', `multivariateHypergeometric: cannot take ${taken} of ${balls} balls`)
  const share = div(m, total)
  const covarianceScale = div(mul(n, sub(total, n)), sub(total, 1))
  return defineDistribution({
    name: 'multivariateHypergeometric',
    params: { counts: m, draws: n },
    support: { kind: 'counts', total: taken },
    batchShape: [],
    eventShape: [k],
    logProb: (x) => {
      const whole = equal(x, cast(cast(x, 'int32'), 'float64'))
      const inside = logicalAnd(logicalAnd(greaterEqual(x, 0), lessEqual(x, m)), whole)
      const safe = where(inside, x, 0)
      const lp = sub(sum(lbinom(m, safe), -1), lbinom(total, n))
      const sums = equal(sum(x, -1), n)
      const outside = sum(where(inside, 0, 1), -1)
      return where(logicalAnd(sums, less(outside, 1)), lp, Number.NEGATIVE_INFINITY)
    },
    sample: (key: Key, shape) => {
      // Colour by colour: the balls of colour i among those still to take are hypergeometric over the balls left, and
      // the last colour takes the rest. Each row costs the draws, not the balls in the urn.
      const rows = shape.reduce((a, b) => a * b, 1)
      const counts = toFlat(m)
      let ballsLeft = balls
      let left: Value = full([rows], taken)
      const columns: Value[] = []
      for (const [i, c] of counts.entries()) {
        if (i === k - 1) {
          columns.push(left)
          break
        }
        const x = hypergeometric(full([rows], ballsLeft), full([rows], c), left).sample(foldIn(key, i))
        columns.push(x)
        left = sub(left, x)
        ballsLeft -= c
      }
      return reshape(stack(columns, -1), [...shape, k])
    },
    mean: () => mul(share, n),
    variance: () => mul(mul(covarianceScale, share), sub(1, share)),
    mode: () => unavailable('multivariateHypergeometric', 'mode'),
    entropy: () => unavailable('multivariateHypergeometric', 'entropy'),
  })
}

/**
 * The normal-inverse-gamma over a pair (x, s2): s2 is inverse-gamma with shape a and scale b, and x given s2 is normal
 * with mean mu and variance s2 / lambda (scipy.stats.normal_inverse_gamma). It is the conjugate prior of a normal whose
 * mean and variance are both unknown.
 *
 * @param mu - Mean of x.
 * @param lambda - How many observations the prior on the mean is worth (positive).
 * @param a - Shape of the inverse gamma (positive).
 * @param b - Scale of the inverse gamma (positive).
 * @returns The distribution over `[..., 2]` points `(x, s2)`; the parameters broadcast.
 * @concept distributions
 * @index distribution Normal-inverse-gamma, conjugate prior of a normal's mean and variance.
 * @example
 * ```ts
 * import { normalInverseGamma } from 'omai-engine/dists'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(normalInverseGamma(1, 2, 3, 4).mean()) // => [1, 2]
 * ```
 */
export function normalInverseGamma(mu: TensorLike, lambda: TensorLike, a: TensorLike, b: TensorLike): Distribution {
  const [m, l, shapeA, scaleB] = promoteFloat(mu, lambda, a, b) as [Value, Value, Value, Value]
  validateParams('normalInverseGamma', {
    mu: [m, 'real'],
    lambda: [l, 'positive'],
    a: [shapeA, 'positive'],
    b: [scaleB, 'positive'],
  })
  const zero = mul(add(add(add(m, l), shapeA), scaleB), 0)
  const batchShape = zero.shape
  const pair = (first: Value, second: Value): Value => stack([add(first, zero), add(second, zero)], -1)
  return defineDistribution({
    name: 'normalInverseGamma',
    params: { mu: m, lambda: l, a: shapeA, b: scaleB },
    // x is real, s2 positive: a sampler moves s2 on its log.
    support: { kind: 'product', parts: [{ kind: 'real' }, { kind: 'positive' }] },
    batchShape,
    eventShape: [2],
    logProb: (x) => {
      const value = coordinateOf(x, 0)
      const variance = coordinateOf(x, 1)
      const inside = greater(variance, 0)
      const s2 = where(inside, variance, 1)
      const inverseGammaPart = sub(
        sub(sub(mul(shapeA, log(scaleB)), lgamma(shapeA)), mul(add(shapeA, 1), log(s2))),
        div(scaleB, s2),
      )
      const normalPart = mul(add(add(div(mul(l, square(sub(value, m))), s2), log(div(s2, l))), LOG_2PI), -0.5)
      return where(inside, add(inverseGammaPart, normalPart), Number.NEGATIVE_INFINITY)
    },
    rsample: (key: Key, shape) => {
      const full = [...shape, ...batchShape]
      // An inverse-gamma draw is the scale over a gamma draw.
      const s2 = div(scaleB, gammaSample(foldIn(key, 0), add(shapeA, zero), shape))
      const x = add(m, mul(sqrt(div(s2, l)), normalNoise(foldIn(key, 1), full)))
      return stack([x, s2], -1)
    },
    mean: () => pair(m, where(greater(shapeA, 1), div(scaleB, sub(shapeA, 1)), Number.POSITIVE_INFINITY)),
    variance: () =>
      pair(
        where(greater(shapeA, 1), div(scaleB, mul(l, sub(shapeA, 1))), Number.POSITIVE_INFINITY),
        where(
          greater(shapeA, 2),
          div(square(scaleB), mul(square(sub(shapeA, 1)), sub(shapeA, 2))),
          Number.POSITIVE_INFINITY,
        ),
      ),
    // The joint density is highest at x = mu and s2 = b / (a + 3 / 2).
    mode: () => pair(m, div(scaleB, add(shapeA, 1.5))),
    entropy: () => unavailable('normalInverseGamma', 'entropy'),
  })
}
