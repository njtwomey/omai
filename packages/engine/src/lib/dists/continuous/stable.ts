/**
 * The stable laws of scipy.stats.levy_stable (S1 parameterisation): the only limits of normalised sums, heavier tailed
 * than the normal for alpha below 2, with no finite variance and, at alpha 1 and below, no mean.
 */

import { stableCdf, stablePdf } from '../../numerics/special/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  arctan,
  cos,
  div,
  equal,
  greater,
  greaterEqual,
  log,
  mul,
  neg,
  pow,
  promoteFloat,
  sin,
  sub,
  type Tensor,
  type TensorLike,
  tan,
  type Value,
  where,
} from '../../tensor/index.ts'
import { concreteTwin, numericEntropy, numericMode, numericPpf } from '../_numeric.ts'
import { uniformOpen } from '../_sampling.ts'
import { batchShapeOf, broadcastBatch, type Distribution, defineDistribution, validateParams } from '../distribution.ts'

/**
 * The Lévy alpha-stable distribution (scipy.stats.levy_stable, S1 parameterisation): alpha sets the tail (2 is a normal
 * with variance 2 scale^2, 1 with beta 0 a Cauchy), beta the skew.
 *
 * @param alpha - Tail index in (0, 2].
 * @param beta - Skew in [-1, 1].
 * @param loc - Location (the mean when alpha > 1). At alpha = 1 with skew the law is also moved by
 *   2 beta scale log(scale) / pi, as S1 and scipy do.
 * @param scale - Scale (positive).
 * @returns The distribution; the density and CDF integrate Nolan's formulas, quantiles invert the CDF, and
 *   `rsample` is the Chambers-Mallows-Stuck transform of a uniform and an exponential draw. Entropy and mode are
 *   numerical.
 * @concept distributions
 * @index distribution Lévy alpha-stable laws with heavy tails and skew.
 * @example
 * ```ts
 * import { levyStable } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(levyStable(1, 0).cdf(1)) // => 0.75
 * ```
 */
export function levyStable(
  alpha: TensorLike,
  beta: TensorLike,
  loc: TensorLike = 0,
  scale: TensorLike = 1,
): Distribution {
  const [a, b, mu, s] = promoteFloat(alpha, beta, loc, scale) as [Value, Value, Value, Value]
  validateParams('levyStable', {
    alpha: [a, 'positive'],
    beta: [b, 'finite'],
    loc: [mu, 'real'],
    scale: [s, 'positive'],
  })
  validateParams('levyStable', {
    '2 - alpha': [sub(2, a), 'nonNegative'],
    '1 - beta^2': [sub(1, mul(b, b)), 'nonNegative'],
  })
  const batchShape = batchShapeOf(a, b, mu, s)
  const spread = (v: Value): Value => broadcastBatch(v, batchShape)
  // In S1 the alpha = 1 law's location moves by 2 beta scale log(scale) / pi.
  const centre = where(equal(a, 1), add(mu, mul(mul(2 / Math.PI, b), mul(s, log(s)))), mu)
  const z = (x: Value): Value => div(sub(x, centre), s)
  const concrete = concreteTwin([a, b, mu, s], (w, x, y, u) =>
    levyStable(w as Tensor, x as Tensor, y as Tensor, u as Tensor),
  )
  // Where the mass is: S1 puts it beta tan(pi alpha / 2) scales from loc, which runs off as alpha nears 1.
  const bulk = (): Value => {
    const apart = equal(a, 1)
    const offset = mul(b, tan(mul(where(apart, 0.5, a), Math.PI / 2)))
    return add(centre, mul(s, where(apart, 0, offset)))
  }
  const self: Distribution = defineDistribution({
    name: 'levyStable',
    params: { alpha: a, beta: b, loc: mu, scale: s },
    support: { kind: 'real' },
    batchShape,
    logProb: (x) => sub(log(stablePdf(z(x), a, b)), log(s)),
    cdf: (x) => stableCdf(z(x), a, b),
    // The upper tail is the lower tail of the mirrored law.
    sf: (x) => stableCdf(neg(z(x)), a, neg(b)),
    ppf: (q) => numericPpf(self, concrete, q),
    rsample: (key: Key, shape) => {
      const full = [...shape, ...batchShape]
      const angle = mul(sub(uniformOpen(foldIn(key, 0), full), 0.5), Math.PI)
      const wait = neg(log(uniformOpen(foldIn(key, 1), full)))
      const one = equal(a, 1)
      // alpha = 1.
      const lean = add(Math.PI / 2, mul(b, angle))
      const unit = mul(
        2 / Math.PI,
        sub(mul(lean, tan(angle)), mul(b, log(div(mul(mul(Math.PI / 2, wait), cos(angle)), lean)))),
      )
      // alpha != 1.
      const safe = where(one, 0.5, a)
      const tilt = mul(b, tan(mul(safe, Math.PI / 2)))
      const offset = div(arctan(tilt), safe)
      const stretch = pow(add(1, mul(tilt, tilt)), div(0.5, safe))
      const moved = mul(safe, add(angle, offset))
      const other = mul(
        mul(stretch, div(sin(moved), pow(cos(angle), div(1, safe)))),
        pow(div(cos(sub(angle, moved)), wait), div(sub(1, safe), safe)),
      )
      return add(centre, mul(s, where(one, unit, other)))
    },
    mean: () => spread(where(greater(a, 1), mu, Number.NaN)),
    variance: () => spread(where(greaterEqual(a, 2), mul(2, mul(s, s)), Number.POSITIVE_INFINITY)),
    mode: () => {
      const at = bulk()
      return numericMode(self, concrete, sub(at, mul(s, 6)), add(at, mul(s, 6)))
    },
    entropy: () => numericEntropy(self, { kind: 'real', center: bulk(), scale: s }),
  })
  return self
}
