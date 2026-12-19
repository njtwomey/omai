/**
 * Count laws of scipy.stats for particular tails: the log-series, the Planck (a geometric written by its rate), the
 * discrete Laplace, the Yule-Simon and Zipf power laws (and the Zipf law on a finite set), the Skellam difference of two
 * Poisson counts, the beta-negative binomial and the Poisson binomial of unequal trials.
 */

import { OmaiError } from '../../base/index.ts'
import {
  betainc,
  gammainc,
  gammaincc,
  hurwitzZeta,
  lbeta,
  log1mexp,
  logIv,
  zeta,
} from '../../numerics/special/index.ts'
import { foldIn, gammaVariates, type Key, poisson as poissonDraw, uniform as uniformNoise } from '../../random/index.ts'
import {
  abs,
  add,
  arange,
  argmax,
  asTensor,
  broadcastShapes,
  cast,
  ceil,
  concat,
  cumsum,
  div,
  equal,
  exp,
  expm1,
  floor,
  greater,
  greaterEqual,
  isfinite,
  less,
  lessEqual,
  log,
  log1p,
  logicalAnd,
  logicalNot,
  logicalOr,
  maximum,
  minimum,
  mul,
  neg,
  pow,
  promoteFloat,
  reshape,
  searchsorted,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { concreteTwin, discretePpf, integrate } from '../_numeric.ts'
import { discreteSample, elementwiseSample } from '../_sampling.ts'
import { noncentralChi2 } from '../continuous/sampling-distributions.ts'
import { batchShapeOf, broadcastBatch, type Distribution, defineDistribution, validateParams } from '../distribution.ts'
import { cdfBySum, countAxis, entropyBySum, isCount, largest } from './_support.ts'

const positive = (name: string, key: string, v: TensorLike): Value => {
  const [a] = promoteFloat(v) as [Value]
  validateParams(name, { [key]: [a, 'positive'] })
  return a
}

const unit = (name: string, key: string, v: TensorLike): Value => {
  const [a] = promoteFloat(v) as [Value]
  // Open at both ends: at 1 the law has no normaliser.
  validateParams(name, { [key]: [a, 'openUnitInterval'] })
  return a
}

/** `x` where `ok`, else `other`: a moment that does not exist. */
const given = (ok: Value, x: Value, other: number): Value => where(ok, x, other)

/** The values of a discrete law: `k` where it is a count of at least `low`, `low` elsewhere, and where that is. */
function counted(x: Value, low: number): { inside: Value; k: Value } {
  const inside = logicalAnd(isCount(x), greaterEqual(x, low))
  return { inside, k: where(inside, x, low) }
}

/**
 * The entropy of a law with a power-law tail: the sum of -p log p to `terms`, and the rest as the integral of the
 * continuous extension of the pmf from half a step beyond. A pmf falling as k^-(1 + rate) falls as e^(-rate t) in the
 * variable of the integral, so the rule is stretched by 1 / rate where that is above 1 (near the bound the tail is long).
 */
function entropyWithTail(
  formula: (k: Value) => Value,
  low: number,
  batchRank: number,
  rate: Value,
  terms = 4000,
): Value {
  const term = (at: Value): Value => {
    const lp = formula(at)
    return neg(mul(exp(lp), lp))
  }
  const counts = sliceAxis(countAxis(low + terms - 1, batchRank), 0, low, low + terms)
  const rest = integrate(
    // x = edge e^t turns a power tail into an exponential one.
    (t) => {
      const x = mul(low + terms - 0.5, exp(t))
      return mul(term(x), x)
    },
    { kind: 'halfLine', low: 0, scale: div(1, minimum(rate, 1)) },
    batchRank,
  )
  return add(sum(term(counts), 0), rest)
}

/** The log of a tail probability, taken from the other tail when that one is the smaller. */
const logOfTail = (own: Value, other: Value): Value => {
  const small = less(own, other)
  return where(small, log(where(small, own, 1)), log1p(neg(where(small, 0, other))))
}

/** A count law from a formula that holds for real k, masked to the counts from `low`. */
function countLaw(low: number, formula: (k: Value) => Value): (x: Value) => Value {
  return (x) => {
    const { inside, k } = counted(x, low)
    return where(inside, formula(k), Number.NEGATIVE_INFINITY)
  }
}

/** Quantiles of a count law from its distribution function, for laws with support from `low` upwards. */
function ppfOf(
  make: () => Distribution,
  q: Value,
  low: number,
  high: number | Value = Number.POSITIVE_INFINITY,
): Value {
  return discretePpf(make(), q, low, high)
}

/**
 * The log-series (logarithmic) distribution (scipy.stats.logser): P(k) = -p^k / (k log(1 - p)) for k >= 1, the number of
 * individuals per species in Fisher's model of abundance.
 *
 * @param p - Parameter in (0, 1).
 * @returns The distribution; the CDF and entropy sum the pmf.
 * @concept distributions
 * @index distribution Log-series distribution of species abundance.
 * @example
 * ```ts
 * import { logSeries } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(logSeries(0.5).prob(1)).toFixed(4) // => '0.7213'
 * ```
 */
export function logSeries(p: TensorLike): Distribution {
  const q = unit('logSeries', 'p', p)
  const batchShape = batchShapeOf(q)
  const norm = (): Value => neg(log1p(neg(q)))
  const logPmf = countLaw(1, (k) => sub(sub(mul(k, log(q)), log(k)), log(norm())))
  // P(X > k) is the integral of t^k / (1 - t) from 0 to p over the normaliser; t = p e^(-v / (k + 1)) turns it into
  // p^(k + 1) / (k + 1) times an integral that neither cancels nor underflows.
  const logSf = (x: Value): Value => {
    const k = floor(x)
    const ok = greaterEqual(k, 1)
    const batch = broadcastShapes(x.shape, batchShape)
    const next = add(where(ok, k, 1), add(zeros(batch), 1))
    const rest = integrate(
      (v) => div(exp(neg(v)), neg(expm1(sub(log(q), div(v, next))))),
      { kind: 'halfLine', low: 0, scale: 1 },
      batch.length,
    )
    const tail = sub(add(sub(mul(next, log(q)), log(next)), log(rest)), log(norm()))
    return where(ok, tail, 0)
  }
  const cdf = (x: Value): Value => neg(expm1(logSf(x)))
  const mean = (): Value => div(q, mul(sub(1, q), norm()))
  const twin = concreteTwin([q], (a) => logSeries(a as Tensor))
  return defineDistribution({
    name: 'logSeries',
    params: { p: q },
    support: { kind: 'integerInterval', low: 1, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf,
    sf: (x) => exp(logSf(x)),
    logSf,
    logCdf: (x) => log1mexp(logSf(x)),
    ppf: (u) => ppfOf(twin, u, 1),
    sample: (key: Key, shape) =>
      elementwiseSample(key, [q], shape, batchShape, (k, pp = 0.5) => {
        // Kemp's generator: at most a few uniform draws whatever p is (numpy's logseries).
        const r = Math.log1p(-pp)
        for (let attempt = 0; ; attempt++) {
          const [v = 0, u = 0] = uniformNoise(foldIn(k, attempt), [2]).data
          if (v >= pp) return 1
          const w = -Math.expm1(r * u)
          if (v > w * w) return v >= w ? 1 : 2
          const count = Math.floor(1 + Math.log(v) / Math.log(w))
          if (v > 0 && count >= 1) return count
        }
      }),
    mean: () => broadcastBatch(mean(), batchShape),
    variance: () => mul(mean(), sub(div(1, sub(1, q)), mean())),
    mode: () => broadcastBatch(asTensor(1), batchShape),
    entropy: () => entropyBySum(logPmf, Math.ceil(50 / -Math.log(largest(q))) + 50, batchShape.length),
  })
}

/**
 * The Planck distribution (scipy.stats.planck): P(k) = (1 - e^-lambda) e^(-lambda k) for k >= 0, a geometric written by
 * its rate, as the number of quanta in a mode at a temperature.
 *
 * @param lambda - Rate (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Planck (discrete exponential) distribution.
 * @example
 * ```ts
 * import { planck } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(planck(Math.log(2)).mean()) // => 1
 * ```
 */
export function planck(lambda: TensorLike): Distribution {
  const l = positive('planck', 'lambda', lambda)
  const batchShape = batchShapeOf(l)
  const logC = (): Value => log1mexp(neg(l))
  const logPmf = countLaw(0, (k) => sub(logC(), mul(l, k)))
  const logSf = (x: Value): Value => {
    const k = floor(x)
    return where(greaterEqual(k, 0), mul(neg(l), add(k, 1)), 0)
  }
  const quantile = (q: Value): Value => maximum(ceil(sub(div(neg(log1p(neg(q))), l), 1)), 0)
  return defineDistribution({
    name: 'planck',
    params: { lambda: l },
    support: { kind: 'integerInterval', low: 0, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf: (x) => neg(expm1(logSf(x))),
    sf: (x) => exp(logSf(x)),
    logSf,
    ppf: (q) => where(greater(q, 0), quantile(q), -1),
    sample: (key: Key, shape) =>
      elementwiseSample(key, [l], shape, batchShape, (k, rate = 1) =>
        Math.floor(-Math.log1p(-(uniformNoise(k, []).data[0] ?? 0)) / rate),
      ),
    mean: () => div(1, expm1(l)),
    variance: () => div(exp(neg(l)), square(expm1(neg(l)))),
    mode: () => broadcastBatch(asTensor(0), batchShape),
    entropy: () => sub(div(mul(l, exp(neg(l))), neg(expm1(neg(l)))), logC()),
  })
}

/**
 * The discrete Laplace distribution (scipy.stats.dlaplace): P(k) = tanh(a / 2) e^(-a |k|) on the integers, the noise of
 * the geometric mechanism of differential privacy.
 *
 * @param a - Decay rate (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Discrete (two-sided geometric) Laplace distribution.
 * @example
 * ```ts
 * import { discreteLaplace } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(discreteLaplace(1).cdf(-1)) + item(discreteLaplace(1).cdf(0)) // => 1
 * ```
 */
export function discreteLaplace(a: TensorLike): Distribution {
  const rate = positive('discreteLaplace', 'a', a)
  const batchShape = batchShapeOf(rate)
  const logNorm = (): Value => sub(log1mexp(neg(rate)), log1p(exp(neg(rate))))
  const whole = (x: Value): Value => equal(floor(x), x)
  const logPmf = (x: Value): Value => where(whole(x), sub(logNorm(), mul(rate, abs(x))), Number.NEGATIVE_INFINITY)
  // 1 / (e^a + 1), the mass on either side.
  const side = (): Value => div(1, add(exp(rate), 1))
  const logCdf = (x: Value): Value => {
    const k = floor(x)
    const above = log1p(neg(mul(exp(mul(neg(rate), k)), side())))
    return where(greaterEqual(k, 0), above, add(mul(rate, add(k, 1)), log(side())))
  }
  const cdf = (x: Value): Value => exp(logCdf(x))
  // The law is symmetric: P(X > k) = P(X <= -k - 1).
  const mirrored = (x: Value): Value => sub(neg(floor(x)), 1)
  const quantile = (q: Value): Value => {
    const c = add(1, exp(rate))
    const low = less(q, div(1, add(1, exp(neg(rate)))))
    const up = ceil(where(low, sub(div(log(mul(q, c)), rate), 1), div(neg(log(mul(sub(1, q), c))), rate)))
    const below = sub(up, 1)
    return where(greaterEqual(cdf(below), q), below, up)
  }
  return defineDistribution({
    name: 'discreteLaplace',
    params: { a: rate },
    support: { kind: 'integerInterval', low: Number.NEGATIVE_INFINITY, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf,
    sf: (x) => cdf(mirrored(x)),
    logCdf,
    logSf: (x) => logCdf(mirrored(x)),
    ppf: quantile,
    sample: (key: Key, shape) =>
      elementwiseSample(key, [rate], shape, batchShape, (k, r = 1) => {
        // The difference of two geometric counts with success probability 1 - e^-a.
        const [u = 0, v = 0] = uniformNoise(k, [2]).data
        return Math.floor(-Math.log1p(-u) / r) - Math.floor(-Math.log1p(-v) / r)
      }),
    mean: () => broadcastBatch(asTensor(0), batchShape),
    variance: () => div(mul(2, exp(rate)), square(expm1(rate))),
    mode: () => broadcastBatch(asTensor(0), batchShape),
    // E|k| = 1 / sinh(a).
    entropy: () => sub(div(mul(rate, 2), sub(exp(rate), exp(neg(rate)))), logNorm()),
  })
}

/**
 * The Yule-Simon distribution (scipy.stats.yulesimon): P(k) = alpha B(k, alpha + 1) for k >= 1, the power law of
 * preferential attachment.
 *
 * @param alpha - Tail index (positive); P(k) falls as k^-(alpha + 1).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Yule-Simon distribution of preferential attachment.
 * @example
 * ```ts
 * import { yuleSimon } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(yuleSimon(3).mean()) // => 1.5
 * ```
 */
export function yuleSimon(alpha: TensorLike): Distribution {
  const a = positive('yuleSimon', 'alpha', alpha)
  const batchShape = batchShapeOf(a)
  const formula = (k: Value): Value => add(log(a), lbeta(k, add(a, 1)))
  const logPmf = countLaw(1, formula)
  // P(X > k) = k B(k, alpha + 1).
  const logSf = (x: Value): Value => {
    const k = floor(x)
    const ok = greaterEqual(k, 1)
    const at = where(ok, k, 1)
    return where(ok, add(log(at), lbeta(at, add(a, 1))), 0)
  }
  const twin = concreteTwin([a], (v) => yuleSimon(v as Tensor))
  return defineDistribution({
    name: 'yuleSimon',
    params: { alpha: a },
    support: { kind: 'integerInterval', low: 1, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf: (x) => neg(expm1(logSf(x))),
    sf: (x) => exp(logSf(x)),
    logSf,
    ppf: (q) => ppfOf(twin, q, 1),
    sample: (key: Key, shape) =>
      elementwiseSample(key, [a], shape, batchShape, (k, index = 1) => {
        // A geometric count whose success probability is e^-(W / alpha) with W a unit exponential.
        const [u = 0, v = 0] = uniformNoise(k, [2]).data
        const p = Math.exp(Math.log1p(-u) / index)
        return Math.max(1, Math.ceil(Math.log1p(-v) / Math.log1p(-p)))
      }),
    mean: () => given(greater(a, 1), div(a, sub(a, 1)), Number.POSITIVE_INFINITY),
    variance: () => given(greater(a, 2), div(square(a), mul(square(sub(a, 1)), sub(a, 2))), Number.POSITIVE_INFINITY),
    mode: () => broadcastBatch(asTensor(1), batchShape),
    // The pmf falls as k^-(alpha + 1).
    entropy: () => entropyWithTail(formula, 1, batchShape.length, a),
  })
}

/**
 * The Zipf (zeta) distribution (scipy.stats.zipf): P(k) = k^-a / zeta(a) for k >= 1.
 *
 * @param a - Exponent (above 1).
 * @returns The distribution; the CDF uses the Hurwitz zeta function.
 * @concept distributions
 * @index distribution Zipf (zeta) power law over ranks.
 * @example
 * ```ts
 * import { zipf } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(zipf(2).prob(1)) - 6 / Math.PI ** 2) < 1e-15 // => true
 * ```
 */
export function zipf(a: TensorLike): Distribution {
  const s = positive('zipf', 'a', a)
  validateParams('zipf', { 'a - 1': [sub(s, 1), 'positive'] })
  const batchShape = batchShapeOf(s)
  const formula = (k: Value): Value => sub(mul(neg(s), log(k)), log(zeta(s)))
  const logPmf = countLaw(1, formula)
  const sf = (x: Value): Value => {
    const k = floor(x)
    const ok = greaterEqual(k, 1)
    return where(ok, div(hurwitzZeta(s, add(where(ok, k, 1), 1)), zeta(s)), 1)
  }
  // E[X^r] = zeta(a - r) / zeta(a), finite for a > r + 1.
  const moment = (r: number): Value => {
    const ok = greater(s, r + 1)
    return given(ok, div(zeta(where(ok, sub(s, r), 2)), zeta(s)), Number.POSITIVE_INFINITY)
  }
  const twin = concreteTwin([s], (v) => zipf(v as Tensor))
  return defineDistribution({
    name: 'zipf',
    params: { a: s },
    support: { kind: 'integerInterval', low: 1, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf: (x) => sub(1, sf(x)),
    sf,
    ppf: (q) => ppfOf(twin, q, 1),
    sample: (key: Key, shape) =>
      elementwiseSample(key, [s], shape, batchShape, (k, e = 2) => {
        // Devroye's rejection from the floor of a Pareto draw. Near a = 1 the draws reach past 2^53, where 1 + 1/x is 1:
        // t - 1 is taken as expm1((a - 1) log1p(1 / x)) so that the test still sees how far x is in the tail.
        const bLess = Math.expm1((e - 1) * Math.LN2)
        for (let attempt = 0; ; attempt++) {
          const [u = 0, v = 0] = uniformNoise(foldIn(k, attempt), [2]).data
          const x = Math.floor((1 - u) ** (-1 / (e - 1)))
          const tLess = Math.expm1((e - 1) * Math.log1p(1 / x))
          if ((v * x * tLess) / bLess <= (1 + tLess) / (1 + bLess)) return x
        }
      }),
    mean: () => moment(1),
    variance: () => {
      const ok = greater(s, 3)
      return given(ok, sub(moment(2), square(moment(1))), Number.POSITIVE_INFINITY)
    },
    mode: () => broadcastBatch(asTensor(1), batchShape),
    // The pmf falls as k^-a.
    entropy: () => entropyWithTail(formula, 1, batchShape.length, sub(s, 1)),
  })
}

/**
 * The Zipf law on ranks 1 to n (scipy.stats.zipfian): P(k) = k^-a / H(n, a), with H the generalised harmonic number.
 *
 * @param a - Exponent (non-negative; 0 is uniform).
 * @param n - The number of ranks (a positive integer).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Zipf law over a finite number of ranks.
 * @example
 * ```ts
 * import { zipfian } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(zipfian(0, 4).prob(2)) // => 0.25
 * ```
 */
export function zipfian(a: TensorLike, n: number): Distribution {
  const [s] = promoteFloat(a) as [Value]
  validateParams('zipfian', { a: [s, 'nonNegative'] })
  if (!Number.isInteger(n) || n < 1) throw new OmaiError('value', 'zipfian: n must be a positive integer')
  const batchShape = batchShapeOf(s)
  const ranks = (): Value => sliceAxis(countAxis(n, batchShape.length), 0, 1, n + 1)
  // H(n, a - r), the normaliser of the moment of order r.
  const harmonic = (r: number): Value => sum(pow(ranks(), sub(r, s)), 0)
  const logPmf = (x: Value): Value => {
    const { inside, k } = counted(x, 1)
    const ok = logicalAnd(inside, lessEqual(x, n))
    return where(ok, sub(mul(neg(s), log(where(ok, k, 1))), log(harmonic(0))), Number.NEGATIVE_INFINITY)
  }
  const cdf = (x: Value): Value => cdfBySum(logPmf, x, n, batchShape)
  const twin = concreteTwin([s], (v) => zipfian(v as Tensor, n))
  return defineDistribution({
    name: 'zipfian',
    params: { a: s, n: asTensor(n) },
    support: { kind: 'integerInterval', low: 1, high: n },
    batchShape,
    logProb: logPmf,
    cdf,
    ppf: (q) => ppfOf(twin, q, 1, n),
    sample: (key: Key, shape) => {
      const full = [...shape, ...batchShape]
      return discreteSample([s], full, 'float64', ([values]) => {
        // One running sum of the weights per exponent, and every draw of it found by a binary search.
        const exponents = toFlat(broadcastBatch(values as Tensor, batchShape))
        const draws = shape.reduce((a, b) => a * b, 1)
        const u = reshape(uniformNoise(key, [draws, exponents.length]), [draws, exponents.length])
        const columns = exponents.map((e, b) => {
          const running = cumsum(pow(arange(1, n + 1), -e))
          const total = sliceAxis(running, 0, n - 1, n)
          const at = searchsorted(running, mul(sliceAxis(u, 1, b, b + 1), total), 'left')
          return minimum(add(cast(at, 'float64'), 1), n)
        })
        return reshape(concat(columns, 1), full) as Tensor
      })
    },
    mean: () => div(harmonic(1), harmonic(0)),
    variance: () => sub(div(harmonic(2), harmonic(0)), square(div(harmonic(1), harmonic(0)))),
    mode: () => broadcastBatch(asTensor(1), batchShape),
    entropy: () => entropyBySum(logPmf, n, batchShape.length),
  })
}

/**
 * The Skellam distribution (scipy.stats.skellam): the difference of two independent Poisson counts, as a score margin.
 *
 * @param mu1 - Mean of the first count (positive).
 * @param mu2 - Mean of the count subtracted (positive).
 * @returns The distribution on the integers; the CDF is a noncentral chi-squared probability.
 * @concept distributions
 * @index distribution Skellam distribution of a difference of Poisson counts.
 * @example
 * ```ts
 * import { skellam } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(skellam(5, 2).mean()) // => 3
 * ```
 */
export function skellam(mu1: TensorLike, mu2: TensorLike): Distribution {
  const a = positive('skellam', 'mu1', mu1)
  const b = positive('skellam', 'mu2', mu2)
  const batchShape = batchShapeOf(a, b)
  const whole = (x: Value): Value => logicalAnd(equal(floor(x), x), isfinite(x))
  const logPmf = (x: Value): Value => {
    const k = where(whole(x), x, 0)
    const bessel = logIv(abs(k), mul(sqrt(mul(a, b)), 2))
    const lp = add(add(neg(add(a, b)), mul(mul(k, 0.5), sub(log(a), log(b)))), bessel)
    return where(whole(x), lp, Number.NEGATIVE_INFINITY)
  }
  // P(X <= k) is a noncentral chi-squared probability, on either side of zero.
  const tail = (x: Value, upper: boolean): Value => {
    // The limits at infinity are the wrapper's; here they only have to end.
    const k = where(isfinite(x), minimum(maximum(floor(x), -1e12), 1e12), 0)
    const negative = less(k, 0)
    const below = noncentralChi2(mul(where(negative, k, -1), -2), mul(a, 2))
    const above = noncentralChi2(mul(add(where(negative, 0, k), 1), 2), mul(b, 2))
    return upper
      ? where(negative, below.sf(mul(b, 2)), above.cdf(mul(a, 2)))
      : where(negative, below.cdf(mul(b, 2)), above.sf(mul(a, 2)))
  }
  const reach = (): { low: number; high: number } => {
    const sd = Math.sqrt(largest(add(a, b)))
    return {
      low: Math.floor(-largest(b) - 40 * sd - 30),
      high: Math.ceil(largest(a) + 40 * sd + 30),
    }
  }
  const twin = concreteTwin([a, b], (x, y) => skellam(x as Tensor, y as Tensor))
  return defineDistribution({
    name: 'skellam',
    params: { mu1: a, mu2: b },
    support: { kind: 'integerInterval', low: Number.NEGATIVE_INFINITY, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf: (x) => tail(x, false),
    sf: (x) => tail(x, true),
    logCdf: (x) => logOfTail(tail(x, false), tail(x, true)),
    logSf: (x) => logOfTail(tail(x, true), tail(x, false)),
    ppf: (q) => {
      const out = ppfOf(twin, q, reach().low)
      return where(greater(q, 0), out, Number.NEGATIVE_INFINITY)
    },
    sample: (key: Key, shape) =>
      elementwiseSample(key, [a, b], shape, batchShape, (k, x = 1, y = 1) => {
        const first = poissonDraw(foldIn(k, 0), x, []).data[0] ?? 0
        return first - (poissonDraw(foldIn(k, 1), y, []).data[0] ?? 0)
      }),
    mean: () => sub(a, b),
    variance: () => add(a, b),
    mode: () => {
      const { low, high } = reach()
      const k = reshape(arange(low, high + 1), [high - low + 1, ...batchShape.map(() => 1)])
      return add(cast(argmax(logPmf(k), 0), 'float64'), low)
    },
    entropy: () => {
      const { low, high } = reach()
      const k = reshape(arange(low, high + 1), [high - low + 1, ...batchShape.map(() => 1)])
      const lp = logPmf(k)
      const p = exp(lp)
      return neg(sum(where(greater(p, 0), mul(p, lp), 0), 0))
    },
  })
}

/**
 * The beta-negative binomial (scipy.stats.betanbinom): a negative binomial whose success probability is beta
 * distributed, failures before the n-th success, with a power-law tail.
 *
 * @param n - Successes to wait for (positive).
 * @param a - First shape of the beta (positive); moments of order below a exist.
 * @param b - Second shape (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Beta-negative binomial distribution.
 * @example
 * ```ts
 * import { betaNegativeBinomial } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(betaNegativeBinomial(3, 4, 2).mean()) // => 2
 * ```
 */
export function betaNegativeBinomial(n: TensorLike, a: TensorLike, b: TensorLike): Distribution {
  const r = positive('betaNegativeBinomial', 'n', n)
  const alpha = positive('betaNegativeBinomial', 'a', a)
  const beta = positive('betaNegativeBinomial', 'b', b)
  const batchShape = batchShapeOf(r, alpha, beta)
  const formula = (k: Value): Value => {
    // log C(n + k - 1, k) = -log B(n, k + 1) - log(n + k): the beta function's own large-argument form keeps it exact
    // at any count, where a difference of log-gammas loses every figure once k is large.
    const choose = neg(add(lbeta(r, add(k, 1)), log(add(r, k))))
    return sub(add(choose, lbeta(add(alpha, r), add(beta, k))), lbeta(alpha, beta))
  }
  const logPmf = countLaw(0, formula)
  // The tails of the negative binomial averaged over its success probability p ~ Beta(a, b), so the cost does not grow
  // with the count (summing the pmf would). Those tails move at p = n / (n + k + 1), so the range is split there and each
  // piece is integrated in the log of p (or of q = 1 - p), which resolves the move however small p is.
  //
  // I_q(next, n), the negative binomial's survival side, with p = 1 - q known exactly: near q = 1 the complement is
  // taken in p; further into the tail, where p is too small for q to carry it, it is the gamma limit Q(n, next p).
  // I_p(n, next), the CDF side. Past 1e12 counts it is its gamma limit P(n, next p) (betainc loses its way near 1e16).
  const cumulative = (next: Value, p: Value): Value => {
    const huge = greater(next, 1e12)
    const limit = gammainc(r, where(huge, mul(next, p), 1))
    return where(huge, limit, betainc(r, where(huge, 1, next), where(huge, 0.5, p)))
  }
  const survival = (next: Value, p: Value, q: Value): Value => {
    const load = mul(next, p)
    const near = less(load, 30)
    const huge = greater(next, 1e12)
    const gone = greater(load, add(mul(r, 10), 750))
    const small = logicalOr(huge, logicalAnd(greaterEqual(load, 30), less(p, 1e-8)))
    const limit = logicalAnd(small, logicalNot(gone))
    const skip = logicalOr(logicalOr(near, gone), limit)
    const direct = betainc(where(skip, 1, next), r, where(skip, 0.5, q))
    const far = where(limit, gammaincc(r, where(limit, load, 1)), where(gone, 0, direct))
    return where(logicalAnd(near, logicalNot(huge)), sub(1, cumulative(next, where(near, p, 0))), far)
  }
  const tail = (x: Value, upper: boolean): Value => {
    const batch = broadcastShapes(x.shape, batchShape)
    // k + 1, bounded where the incomplete beta function still converges.
    const next = add(add(minimum(maximum(floor(x), 0), 1e100), 1), zeros(batch))
    const split = div(r, add(r, next))
    const cut = maximum(split, 0.5)
    const logB = lbeta(alpha, beta)
    // The beta density times the width of a step in the log of p (or of q).
    const inP = (logP: Value): Value => exp(sub(add(mul(alpha, logP), mul(sub(beta, 1), log(neg(expm1(logP))))), logB))
    const inQ = (logQ: Value): Value => exp(sub(add(mul(beta, logQ), mul(sub(alpha, 1), log(neg(expm1(logQ))))), logB))
    // p below the split, where the negative binomial's CDF I_p(n, k + 1) is the accurate side.
    const below = integrate(
      (s) => {
        const logP = sub(log(split), s)
        const own = cumulative(next, exp(logP))
        return mul(inP(logP), upper ? sub(1, own) : own)
      },
      { kind: 'halfLine', low: 0, scale: div(1, minimum(alpha, 1)) },
      batch.length,
    )
    // From the split up to a half, and then up to one, where the survival side is the accurate one. The survival side
    // dies within `width` of the split, which is integrated on its own so that a long range does not thin out its nodes.
    const end = log(div(cut, split))
    const width = minimum(log1p(div(add(mul(sqrt(r), 40), 40), r)), end)
    const rising = (s: Value): Value => {
      const logP = add(log(split), s)
      const p = exp(logP)
      const own = survival(next, p, sub(1, p))
      return mul(inP(logP), upper ? own : sub(1, own))
    }
    const middle = add(
      integrate(rising, { kind: 'finite', low: 0, high: width }, batch.length),
      integrate(rising, { kind: 'finite', low: width, high: end }, batch.length),
    )
    const above = integrate(
      (s) => {
        const logQ = sub(log(sub(1, cut)), s)
        const q = exp(logQ)
        const own = survival(next, neg(expm1(logQ)), q)
        return mul(inQ(logQ), upper ? own : sub(1, own))
      },
      { kind: 'halfLine', low: 0, scale: div(1, minimum(beta, 1)) },
      batch.length,
    )
    return add(add(below, middle), above)
  }
  // Each tail is taken from the other when that one is the smaller, so both reach 0 and 1 exactly.
  const smaller = (x: Value, upper: boolean): Value => {
    const own = tail(x, upper)
    const other = tail(x, !upper)
    return where(less(other, own), sub(1, other), own)
  }
  const cdf = (x: Value): Value => where(less(x, 0), 0, smaller(x, false))
  const sf = (x: Value): Value => where(less(x, 0), 1, smaller(x, true))
  const twin = concreteTwin([r, alpha, beta], (x, y, z) => betaNegativeBinomial(x as Tensor, y as Tensor, z as Tensor))
  const mean = (): Value => given(greater(alpha, 1), div(mul(r, beta), sub(alpha, 1)), Number.POSITIVE_INFINITY)
  return defineDistribution({
    name: 'betaNegativeBinomial',
    params: { n: r, a: alpha, b: beta },
    support: { kind: 'integerInterval', low: 0, high: Number.POSITIVE_INFINITY },
    batchShape,
    logProb: logPmf,
    cdf,
    sf,
    logCdf: (x) => logOfTail(cdf(x), sf(x)),
    logSf: (x) => logOfTail(sf(x), cdf(x)),
    ppf: (q) => ppfOf(twin, q, 0),
    sample: (key: Key, shape) =>
      elementwiseSample(key, [r, alpha, beta], shape, batchShape, (k, rr = 1, x = 1, y = 1) => {
        // p from the beta as a ratio of gammas, then the negative binomial as a gamma-Poisson mixture.
        const [g = 1, h = 1] = gammaVariates(foldIn(k, 0), [x, y])
        const p = g / (g + h)
        const rate = ((gammaVariates(foldIn(k, 1), [rr])[0] ?? 0) * (1 - p)) / p
        return poissonDraw(foldIn(k, 2), rate, []).data[0] ?? 0
      }),
    mean,
    variance: () => {
      const ok = greater(alpha, 2)
      const top = mul(mul(mul(r, beta), sub(add(r, alpha), 1)), sub(add(alpha, beta), 1))
      return given(ok, div(top, mul(sub(alpha, 2), square(sub(alpha, 1)))), Number.POSITIVE_INFINITY)
    },
    mode: () => floor(maximum(div(mul(sub(r, 1), sub(beta, 1)), add(alpha, 1)), 0)),
    // The pmf falls as k^-(a + 1).
    entropy: () => entropyWithTail(formula, 0, batchShape.length, alpha),
  })
}

/**
 * The Poisson binomial (scipy.stats.poisson_binom): the number of successes in independent trials whose probabilities
 * differ.
 *
 * @param probs - One success probability per trial `[m]`.
 * @returns The distribution on 0 to m; the pmf is built trial by trial and differentiates in the probabilities.
 * @concept distributions
 * @index distribution Poisson binomial: successes of trials with unequal probabilities.
 * @example
 * ```ts
 * import { poissonBinomial } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(poissonBinomial([0.5, 0.5]).prob(1)) // => 0.5
 * ```
 */
export function poissonBinomial(probs: TensorLike): Distribution {
  const [p] = promoteFloat(probs) as [Value]
  validateParams('poissonBinomial', { probs: [p, 'unitInterval'] })
  if (p.shape.length !== 1) throw new OmaiError('shape', 'poissonBinomial: probs must be a vector')
  const m = p.shape[0] ?? 0
  const none = zeros([1])
  // The pmf after each trial: it stays as it is with 1 - p and moves up one with p.
  let table: Value = add(none, 1)
  for (let i = 0; i < m; i++) {
    const t = sliceAxis(p, 0, i, i + 1)
    table = add(mul(concat([table, none]), sub(1, t)), mul(concat([none, table]), t))
  }
  const pmf = table
  const logPmf = (x: Value): Value => {
    const { inside, k } = counted(x, 0)
    const ok = logicalAnd(inside, lessEqual(x, m))
    const index = cast(reshape(where(ok, k, 0), [-1]), 'int32')
    const values = reshape(take(pmf, index, 0), x.shape)
    return where(ok, log(values), Number.NEGATIVE_INFINITY)
  }
  const cdf = (x: Value): Value => {
    const k = floor(x)
    const index = cast(reshape(minimum(maximum(k, 0), m), [-1]), 'int32')
    const values = reshape(take(cumsum(pmf, 0), index, 0), x.shape)
    return where(less(k, 0), 0, where(greaterEqual(k, m), 1, values))
  }
  const twin = concreteTwin([p], (v) => poissonBinomial(v as Tensor))
  const mean = sum(p)
  return defineDistribution({
    name: 'poissonBinomial',
    params: { probs: p },
    support: { kind: 'integerInterval', low: 0, high: m },
    batchShape: [],
    logProb: logPmf,
    cdf,
    ppf: (q) => ppfOf(twin, q, 0, m),
    sample: (key: Key, shape) => {
      const trials = uniformNoise(key, [...shape, m])
      return sum(cast(less(trials, p), 'float64'), -1)
    },
    mean: () => mean,
    variance: () => sum(mul(p, sub(1, p))),
    mode: () => cast(argmax(pmf, 0), 'float64'),
    entropy: () => neg(sum(where(greater(pmf, 0), mul(pmf, log(where(greater(pmf, 0), pmf, 1))), 0))),
  })
}
