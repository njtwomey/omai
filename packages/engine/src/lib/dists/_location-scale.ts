// A continuous law with a location and a scale (scipy's `loc` and `scale`) from its standard form: the family writes the
// density, distribution functions, quantiles and moments of z = (x - loc) / scale, and this turns them into a
// Distribution, guarding the ends of the support.
import { foldIn, type Key } from '../random/index.ts'
import {
  add,
  div,
  greaterEqual,
  lessEqual,
  log,
  logicalAnd,
  mul,
  square,
  sub,
  type Value,
  where,
} from '../tensor/index.ts'
import { uniformOpen } from './_sampling.ts'
import { batchShapeOf, broadcastBatch, type Distribution, defineDistribution, type Support } from './distribution.ts'

/** A law of the standard variable z, with its support's ends (absent when unbounded). */
export interface StandardLaw {
  readonly name: string
  /** The shape parameters, which the distribution reports beside `loc` and `scale`. */
  readonly params: Readonly<Record<string, Value>>
  readonly low?: Value | number
  readonly high?: Value | number
  logProb(z: Value): Value
  cdf(z: Value): Value
  sf(z: Value): Value
  logCdf?(z: Value): Value
  logSf?(z: Value): Value
  ppf(q: Value): Value
  isf(q: Value): Value
  /** Standard draws of shape `full` (the sample shape then the batch shape); the quantile of uniforms when absent. */
  draw?(key: Key, full: readonly number[]): Value
  mean(): Value
  variance(): Value
  mode(): Value
  entropy(): Value
}

/** The distribution of loc + scale Z for Z following `law`. */
export function locationScale(law: StandardLaw, loc: Value, scale: Value): Distribution {
  const { low, high } = law
  const batchShape = batchShapeOf(loc, scale, ...Object.values(law.params))
  const z = (x: Value): Value => div(sub(x, loc), scale)
  const at = (v: Value | number): Value => add(loc, mul(scale, v))
  const interior =
    low !== undefined && high !== undefined
      ? mul(add(low, high), 0.5)
      : low !== undefined
        ? add(low, 1)
        : high !== undefined
          ? sub(high, 1)
          : 0
  // The value the family's formulas are asked about: z inside the support, an interior point outside.
  const within = (v: Value, inside: Value | null): Value => (inside === null ? v : where(inside, v, interior))
  const insideOf = (v: Value): Value | null => {
    const above = low === undefined ? null : greaterEqual(v, low)
    const below = high === undefined ? null : lessEqual(v, high)
    return above === null ? below : below === null ? above : logicalAnd(above, below)
  }
  const tails = (x: Value, f: (v: Value) => Value, atLow: number, atHigh: number): Value => {
    const v = z(x)
    let out = f(within(v, insideOf(v)))
    if (low !== undefined) out = where(lessEqual(v, low), atLow, out)
    if (high !== undefined) out = where(greaterEqual(v, high), atHigh, out)
    return out
  }
  const quantile = (q: Value, out: Value): Value =>
    where(logicalAnd(greaterEqual(q, 0), lessEqual(q, 1)), out, Number.NaN)
  const b = (v: Value): Value => broadcastBatch(v, batchShape)
  const support: Support =
    low === undefined
      ? high === undefined
        ? { kind: 'real' }
        : { kind: 'lessThan', high: at(high) }
      : high === undefined
        ? { kind: 'greaterThan', low: at(low) }
        : { kind: 'interval', low: at(low), high: at(high) }
  return defineDistribution({
    name: law.name,
    params: { ...law.params, loc, scale },
    support,
    batchShape,
    logProb: (x) => {
      const v = z(x)
      const inside = insideOf(v)
      const lp = sub(law.logProb(within(v, inside)), log(scale))
      return inside === null ? lp : where(inside, lp, Number.NEGATIVE_INFINITY)
    },
    cdf: (x) => tails(x, law.cdf, 0, 1),
    sf: (x) => tails(x, law.sf, 1, 0),
    logCdf: (x) => tails(x, law.logCdf ?? ((v) => log(law.cdf(v))), Number.NEGATIVE_INFINITY, 0),
    logSf: (x) => tails(x, law.logSf ?? ((v) => log(law.sf(v))), 0, Number.NEGATIVE_INFINITY),
    ppf: (q) => quantile(q, at(law.ppf(q))),
    isf: (q) => quantile(q, at(law.isf(q))),
    rsample: (key, shape) => {
      const full = [...shape, ...batchShape]
      const draws = law.draw ? law.draw(foldIn(key, 0), full) : law.ppf(uniformOpen(key, full))
      return at(draws)
    },
    mean: () => b(at(law.mean())),
    variance: () => b(mul(square(scale), law.variance())),
    mode: () => b(at(law.mode())),
    entropy: () => b(add(law.entropy(), log(scale))),
  })
}
