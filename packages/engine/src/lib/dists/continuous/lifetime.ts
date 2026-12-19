/**
 * Laws of sizes and lifetimes on the positive half line, as scipy.stats with its `loc` and `scale`: Rayleigh, Maxwell,
 * chi, Nakagami and Rice (lengths of Gaussian vectors), generalised gamma, Gompertz, the Burr III and XII families,
 * log-logistic (scipy's fisk), Lomax and the power law.
 */

import { EULER_GAMMA } from '../../base/index.ts'
import {
  digamma,
  expn,
  gammainc,
  gammaincc,
  gammainccinv,
  gammaincinv,
  i0e,
  i1e,
  lbeta,
  lgamma,
  log1mexp,
  log1pexp,
} from '../../numerics/special/index.ts'
import { foldIn, normal as normalNoise } from '../../random/index.ts'
import {
  abs,
  add,
  asTensor,
  broadcastShapes,
  div,
  exp,
  expm1,
  greater,
  less,
  log,
  log1p,
  maximum,
  mul,
  neg,
  pow,
  promoteFloat,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
  where,
} from '../../tensor/index.ts'
import { locationScale } from '../_location-scale.ts'
import { concreteTwin, numericEntropy, numericMode, numericMoments, polishIsf, quantileEntropy } from '../_numeric.ts'
import { type Distribution, defineDistribution, validateParams } from '../distribution.ts'
import { noncentralChi2 } from './sampling-distributions.ts'

const spread = (loc: TensorLike, scale: TensorLike, name: string): [Value, Value] => {
  const [mu, s] = promoteFloat(loc, scale) as [Value, Value]
  validateParams(name, { loc: [mu, 'real'], scale: [s, 'positive'] })
  return [mu, s]
}

const shapeParam = (name: string, key: string, v: TensorLike): Value => {
  const [a] = promoteFloat(v) as [Value]
  validateParams(name, { [key]: [a, 'positive'] })
  return a
}

/** `x` where `ok`, else `other`: a moment that does not exist. */
const given = (ok: Value, x: Value, other: number): Value => where(ok, x, other)

/**
 * The Rayleigh distribution, the length of a two-dimensional standard Gaussian vector (scipy.stats.rayleigh).
 *
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Rayleigh distribution.
 * @example
 * ```ts
 * import { rayleigh } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(rayleigh().mode()) // => 1
 * ```
 */
export function rayleigh(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'rayleigh')
  const logSf = (z: Value): Value => mul(square(z), -0.5)
  return locationScale(
    {
      name: 'rayleigh',
      params: {},
      low: 0,
      logProb: (z) => sub(log(z), mul(square(z), 0.5)),
      cdf: (z) => neg(expm1(logSf(z))),
      sf: (z) => exp(logSf(z)),
      logCdf: (z) => log1mexp(logSf(z)),
      logSf,
      ppf: (q) => sqrt(mul(log1p(neg(q)), -2)),
      isf: (q) => sqrt(mul(log(q), -2)),
      mean: () => asTensor(Math.sqrt(Math.PI / 2)),
      variance: () => asTensor(2 - Math.PI / 2),
      mode: () => asTensor(1),
      entropy: () => asTensor(1 + EULER_GAMMA / 2 - Math.LN2 / 2),
    },
    mu,
    s,
  )
}

// The laws z = sqrt(2 G / c) of a gamma G with shape a, which chi, Maxwell and Nakagami are.
function rootGamma(
  name: string,
  params: Readonly<Record<string, Value>>,
  a: Value,
  c: Value,
  moments: { readonly mean: () => Value; readonly variance: () => Value; readonly entropy: () => Value },
  mu: Value,
  s: Value,
): Distribution {
  // c z^2 / 2 is gamma with shape a.
  const u = (z: Value): Value => mul(mul(c, square(z)), 0.5)
  const at = (g: Value): Value => sqrt(div(mul(g, 2), c))
  return locationScale(
    {
      name,
      params,
      low: 0,
      logProb: (z) => sub(sub(add(add(log(c), log(z)), mul(sub(a, 1), log(u(z)))), u(z)), lgamma(a)),
      cdf: (z) => gammainc(a, u(z)),
      sf: (z) => gammaincc(a, u(z)),
      ppf: (q) => at(gammaincinv(a, q)),
      isf: (q) => at(gammainccinv(a, q)),
      mean: moments.mean,
      variance: moments.variance,
      mode: () => sqrt(div(maximum(sub(mul(a, 2), 1), 0), c)),
      entropy: moments.entropy,
    },
    mu,
    s,
  )
}

/**
 * The Maxwell distribution, the speed of a molecule: the length of a three-dimensional standard Gaussian vector
 * (scipy.stats.maxwell).
 *
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Maxwell-Boltzmann speed distribution.
 * @example
 * ```ts
 * import { maxwell } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(maxwell().mean()) - 2 * Math.sqrt(2 / Math.PI)) < 1e-14 // => true
 * ```
 */
export function maxwell(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'maxwell')
  return rootGamma(
    'maxwell',
    {},
    asTensor(1.5),
    asTensor(1),
    {
      mean: () => asTensor(2 * Math.sqrt(2 / Math.PI)),
      variance: () => asTensor(3 - 8 / Math.PI),
      entropy: () => asTensor(EULER_GAMMA + Math.log(2 * Math.PI) / 2 - 0.5),
    },
    mu,
    s,
  )
}

/**
 * The chi distribution, the length of a standard Gaussian vector with `df` entries (scipy.stats.chi).
 *
 * @param df - Degrees of freedom (positive).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Chi distribution.
 * @example
 * ```ts
 * import { chi } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(chi(4).variance()) + item(chi(4).mean()) ** 2 - 4) < 1e-14 // => true
 * ```
 */
export function chi(df: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const nu = shapeParam('chi', 'df', df)
  const [mu, s] = spread(loc, scale, 'chi')
  const half = mul(nu, 0.5)
  const mean = (): Value => mul(Math.SQRT2, exp(sub(lgamma(add(half, 0.5)), lgamma(half))))
  return rootGamma(
    'chi',
    { df: nu },
    half,
    asTensor(1),
    {
      mean,
      variance: () => sub(nu, square(mean())),
      entropy: () => add(lgamma(half), mul(sub(sub(nu, Math.LN2), mul(sub(nu, 1), digamma(half))), 0.5)),
    },
    mu,
    s,
  )
}

/**
 * The Nakagami distribution of fading amplitudes, the root of a gamma with mean one (scipy.stats.nakagami).
 *
 * @param nu - Shape (positive; 1 gives a Rayleigh).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Nakagami distribution of amplitudes.
 * @example
 * ```ts
 * import { nakagami } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(nakagami(2).variance()) + item(nakagami(2).mean()) ** 2 - 1) < 1e-14 // => true
 * ```
 */
export function nakagami(nu: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const m = shapeParam('nakagami', 'nu', nu)
  const [mu, s] = spread(loc, scale, 'nakagami')
  const mean = (): Value => div(exp(sub(lgamma(add(m, 0.5)), lgamma(m))), sqrt(m))
  return rootGamma(
    'nakagami',
    { nu: m },
    m,
    mul(m, 2),
    {
      mean,
      variance: () => sub(1, square(mean())),
      entropy: () => sub(add(lgamma(m), sub(m, mul(sub(m, 0.5), digamma(m)))), add(mul(log(m), 0.5), Math.LN2)),
    },
    mu,
    s,
  )
}

/**
 * The Rice distribution, the length of a two-dimensional Gaussian vector whose mean has length `b` (scipy.stats.rice):
 * the amplitude of a signal of size b in Gaussian noise.
 *
 * @param b - Signal size (non-negative; 0 gives a Rayleigh).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf); quantiles come from the noncentral chi-squared.
 * @concept distributions
 * @index distribution Rice distribution of a signal's amplitude in noise.
 * @example
 * ```ts
 * import { rice } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(rice(2).variance()) + item(rice(2).mean()) ** 2 - 6) < 1e-12 // => true
 * ```
 */
export function rice(b: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [v] = promoteFloat(b) as [Value]
  validateParams('rice', { b: [v, 'nonNegative'] })
  const [mu, s] = spread(loc, scale, 'rice')
  const b2 = square(v)
  // z^2 is noncentral chi-squared with 2 degrees of freedom and noncentrality b^2.
  const squared = noncentralChi2(asTensor(2), b2)
  const mean = (): Value => {
    const q = mul(b2, 0.25)
    return mul(Math.sqrt(Math.PI / 2), add(mul(add(1, mul(b2, 0.5)), i0e(q)), mul(mul(b2, 0.5), i1e(q))))
  }
  const standard = (): Distribution =>
    defineDistribution({
      name: 'rice',
      params: { b: v },
      support: { kind: 'positive' },
      batchShape: v.shape,
      logProb: (z) => sub(add(log(z), log(i0e(mul(z, v)))), mul(square(sub(z, v)), 0.5)),
      cdf: (z) => squared.cdf(square(z)),
      mean,
      variance: () => sub(add(2, b2), square(mean())),
      mode: () => asTensor(0),
      entropy: () => asTensor(0),
    })
  const concrete = concreteTwin([v], (c) => rice(c as Tensor))
  return locationScale(
    {
      name: 'rice',
      params: { b: v },
      low: 0,
      logProb: (z) => standard().logProb(z),
      cdf: (z) => squared.cdf(square(z)),
      sf: (z) => squared.sf(square(z)),
      ppf: (q) => sqrt(squared.ppf(q)),
      // The square root of a noncentral chi-squared quantile, polished by two Newton steps on the survival function.
      isf: (q) => {
        const sf = (z: Value): Value => squared.sf(square(z))
        const logPdf = (z: Value): Value => standard().logProb(z)
        return polishIsf(polishIsf(sqrt(squared.isf(q)), q, sf, logPdf), q, sf, logPdf)
      },
      draw: (key, full) => {
        const x = add(normalNoise(foldIn(key, 0), full), v)
        const y = normalNoise(foldIn(key, 1), full)
        return sqrt(add(square(x), square(y)))
      },
      mean,
      variance: () => sub(add(2, b2), square(mean())),
      mode: () => numericMode(standard(), concrete, 0, add(v, 2)),
      // Near the origin for a small b, a bell of unit width around b for a large one: each on the rule that fits it.
      entropy: () => {
        const std = standard()
        const near = numericEntropy(std, { kind: 'halfLine', low: 0, scale: add(v, 1) })
        const far = numericEntropy(std, { kind: 'real', center: mean(), scale: sqrt(std.variance()) })
        return where(less(v, 5), near, far)
      },
    },
    mu,
    s,
  )
}

/**
 * The generalised gamma distribution (scipy.stats.gengamma): z^c is gamma with shape a. It holds the gamma (c = 1),
 * Weibull (a = 1), chi and, for negative c, inverse gamma.
 *
 * @param a - Gamma shape (positive).
 * @param c - Power (not zero).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Generalised gamma distribution.
 * @example
 * ```ts
 * import { generalisedGamma } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(generalisedGamma(3, 1).mean()) // => 3
 * ```
 */
export function generalisedGamma(
  a: TensorLike,
  c: TensorLike,
  loc: TensorLike = 0,
  scale: TensorLike = 1,
): Distribution {
  const shape = shapeParam('generalisedGamma', 'a', a)
  const [power] = promoteFloat(c) as [Value]
  // c = 0 is no law (scipy requires c != 0): every power of z is 1.
  validateParams('generalisedGamma', { c: [power, 'nonZero'] })
  const [mu, s] = spread(loc, scale, 'generalisedGamma')
  const up = greater(power, 0)
  const raised = (z: Value): Value => pow(z, power)
  const root = (g: Value): Value => pow(g, div(1, power))
  const moment = (r: number): Value => {
    const top = add(shape, div(r, power))
    const ok = greater(top, 0)
    return given(ok, exp(sub(lgamma(where(ok, top, 1)), lgamma(shape))), Number.POSITIVE_INFINITY)
  }
  return locationScale(
    {
      name: 'generalisedGamma',
      params: { a: shape, c: power },
      low: 0,
      logProb: (z) => sub(sub(add(log(abs(power)), mul(sub(mul(shape, power), 1), log(z))), raised(z)), lgamma(shape)),
      cdf: (z) => where(up, gammainc(shape, raised(z)), gammaincc(shape, raised(z))),
      sf: (z) => where(up, gammaincc(shape, raised(z)), gammainc(shape, raised(z))),
      ppf: (q) => root(where(up, gammaincinv(shape, q), gammainccinv(shape, q))),
      isf: (q) => root(where(up, gammainccinv(shape, q), gammaincinv(shape, q))),
      mean: () => moment(1),
      variance: () => sub(moment(2), square(moment(1))),
      mode: () => {
        // The density's maximum is at z^c = (a c - 1) / c.
        const top = div(sub(mul(shape, power), 1), power)
        const ok = greater(top, 0)
        return given(ok, root(where(ok, top, 1)), 0)
      },
      entropy: () =>
        sub(add(add(mul(shape, sub(1, digamma(shape))), div(digamma(shape), power)), lgamma(shape)), log(abs(power))),
    },
    mu,
    s,
  )
}

/**
 * The Gompertz distribution, a lifetime whose hazard grows exponentially with age (scipy.stats.gompertz).
 *
 * @param c - Shape (positive).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Gompertz lifetime distribution.
 * @example
 * ```ts
 * import { gompertz } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(gompertz(1).cdf(Math.log(2))) - (1 - Math.exp(-1))) < 1e-15 // => true
 * ```
 */
export function gompertz(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const k = shapeParam('gompertz', 'c', c)
  const [mu, s] = spread(loc, scale, 'gompertz')
  const logSf = (z: Value): Value => mul(neg(k), expm1(z))
  const mean = (): Value => mul(exp(k), expn(1, k))
  const standard = (): Distribution =>
    defineDistribution({
      name: 'gompertz',
      params: { c: k },
      support: { kind: 'positive' },
      batchShape: k.shape,
      logProb: (z) => add(add(log(k), z), logSf(z)),
      mean,
      variance: () => asTensor(0),
      mode: () => asTensor(0),
      entropy: () => asTensor(0),
    })
  return locationScale(
    {
      name: 'gompertz',
      params: { c: k },
      low: 0,
      logProb: (z) => add(add(log(k), z), logSf(z)),
      cdf: (z) => neg(expm1(logSf(z))),
      sf: (z) => exp(logSf(z)),
      logCdf: (z) => log1mexp(logSf(z)),
      logSf,
      ppf: (q) => log1p(div(neg(log1p(neg(q))), k)),
      isf: (q) => log1p(div(neg(log(q)), k)),
      mean,
      variance: () => numericMoments(standard(), { kind: 'halfLine', low: 0, scale: log1p(div(1, k)) }).variance,
      mode: () => {
        const ok = less(k, 1)
        return given(ok, neg(log(where(ok, k, 1))), 0)
      },
      entropy: () => sub(sub(1, log(k)), mean()),
    },
    mu,
    s,
  )
}

// E[z^r] of the two Burr families: d B(first, second), infinite when an argument is not positive.
function burrMoment(d: Value, first: Value, second: Value): Value {
  const ok = greater(first, 0)
  return given(ok, mul(d, exp(lbeta(where(ok, first, 1), second))), Number.POSITIVE_INFINITY)
}

/**
 * The Burr III distribution (scipy.stats.burr), also called Dagum: F(z) = (1 + z^-c)^-d.
 *
 * @param c - First shape (positive); moments of order below c exist.
 * @param d - Second shape (positive).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Burr III (Dagum) distribution.
 * @example
 * ```ts
 * import { burr } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(burr(3, 2).cdf(1)) // => 0.25
 * ```
 */
export function burr(c: TensorLike, d: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const a = shapeParam('burr', 'c', c)
  const b = shapeParam('burr', 'd', d)
  const [mu, s] = spread(loc, scale, 'burr')
  // log (1 + z^-c).
  const tail = (z: Value): Value => log1pexp(mul(neg(a), log(z)))
  const logCdf = (z: Value): Value => mul(neg(b), tail(z))
  const moment = (r: number): Value => burrMoment(b, sub(1, div(r, a)), add(b, div(r, a)))
  const logPdf = (z: Value): Value => sub(sub(add(log(a), log(b)), mul(add(a, 1), log(z))), mul(add(b, 1), tail(z)))
  const ppf = (q: Value): Value => pow(expm1(div(neg(log(q)), b)), div(-1, a))
  const isf = (q: Value): Value => pow(expm1(div(neg(log1p(neg(q))), b)), div(-1, a))
  return locationScale(
    {
      name: 'burr',
      params: { c: a, d: b },
      low: 0,
      logProb: logPdf,
      cdf: (z) => exp(logCdf(z)),
      sf: (z) => neg(expm1(logCdf(z))),
      logCdf,
      logSf: (z) => log1mexp(logCdf(z)),
      ppf,
      isf,
      mean: () => moment(1),
      variance: () => sub(moment(2), square(moment(1))),
      mode: () => {
        const top = sub(mul(a, b), 1)
        const ok = greater(top, 0)
        return given(ok, pow(div(where(ok, top, 1), add(a, 1)), div(1, a)), 0)
      },
      entropy: () => quantileEntropy(logPdf, ppf, isf, broadcastShapes(a.shape, b.shape).length),
    },
    mu,
    s,
  )
}

/**
 * The Burr XII distribution (scipy.stats.burr12), also called Singh-Maddala: 1 - F(z) = (1 + z^c)^-d.
 *
 * @param c - First shape (positive).
 * @param d - Second shape (positive); moments of order below c d exist.
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Burr XII (Singh-Maddala) distribution.
 * @example
 * ```ts
 * import { burr12 } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(burr12(3, 2).sf(1)) // => 0.25
 * ```
 */
export function burr12(c: TensorLike, d: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const a = shapeParam('burr12', 'c', c)
  const b = shapeParam('burr12', 'd', d)
  const [mu, s] = spread(loc, scale, 'burr12')
  return burrTwelve('burr12', { c: a, d: b }, a, b, mu, s)
}

function burrTwelve(
  name: string,
  params: Readonly<Record<string, Value>>,
  a: Value,
  b: Value,
  mu: Value,
  s: Value,
): Distribution {
  // log (1 + z^c).
  const tail = (z: Value): Value => log1pexp(mul(a, log(z)))
  const logSf = (z: Value): Value => mul(neg(b), tail(z))
  const logPdf = (z: Value): Value => sub(add(add(log(a), log(b)), mul(sub(a, 1), log(z))), mul(add(b, 1), tail(z)))
  const moment = (r: number): Value => burrMoment(b, sub(b, div(r, a)), add(1, div(r, a)))
  const ppf = (q: Value): Value => pow(expm1(div(neg(log1p(neg(q))), b)), div(1, a))
  const isf = (q: Value): Value => pow(expm1(div(neg(log(q)), b)), div(1, a))
  return locationScale(
    {
      name,
      params,
      low: 0,
      logProb: logPdf,
      cdf: (z) => neg(expm1(logSf(z))),
      sf: (z) => exp(logSf(z)),
      logCdf: (z) => log1mexp(logSf(z)),
      logSf,
      ppf,
      isf,
      mean: () => moment(1),
      variance: () => sub(moment(2), square(moment(1))),
      mode: () => {
        const ok = greater(a, 1)
        return given(ok, pow(div(where(ok, sub(a, 1), 1), add(mul(a, b), 1)), div(1, a)), 0)
      },
      entropy: () => quantileEntropy(logPdf, ppf, isf, broadcastShapes(a.shape, b.shape).length),
    },
    mu,
    s,
  )
}

/**
 * The log-logistic distribution (scipy.stats.fisk): log z is logistic, the Burr XII with d = 1. A lifetime whose hazard
 * rises then falls.
 *
 * @param c - Shape (positive); moments of order below c exist.
 * @param loc - Location.
 * @param scale - Scale (positive), the median.
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Log-logistic (Fisk) distribution.
 * @example
 * ```ts
 * import { logLogistic } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(logLogistic(3, 0, 5).cdf(5)) // => 0.5
 * ```
 */
export function logLogistic(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const a = shapeParam('logLogistic', 'c', c)
  const [mu, s] = spread(loc, scale, 'logLogistic')
  const law = burrTwelve('logLogistic', { c: a }, a, asTensor(1), mu, s)
  // The entropy has a closed form here: 2 - log c + log scale.
  return { ...law, entropy: () => add(sub(2, log(a)), log(s)) }
}

/**
 * The Lomax distribution (scipy.stats.lomax), a Pareto moved to start at zero: 1 - F(z) = (1 + z)^-c.
 *
 * @param c - Tail index (positive); moments of order below c exist.
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, inf).
 * @concept distributions
 * @index distribution Lomax (Pareto type II) distribution.
 * @example
 * ```ts
 * import { lomax } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(lomax(3).mean()) // => 0.5
 * ```
 */
export function lomax(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const k = shapeParam('lomax', 'c', c)
  const [mu, s] = spread(loc, scale, 'lomax')
  const logSf = (z: Value): Value => mul(neg(k), log1p(z))
  const exists = (order: number, value: Value): Value => given(greater(k, order), value, Number.POSITIVE_INFINITY)
  return locationScale(
    {
      name: 'lomax',
      params: { c: k },
      low: 0,
      logProb: (z) => sub(log(k), mul(add(k, 1), log1p(z))),
      cdf: (z) => neg(expm1(logSf(z))),
      sf: (z) => exp(logSf(z)),
      logCdf: (z) => log1mexp(logSf(z)),
      logSf,
      ppf: (q) => expm1(div(neg(log1p(neg(q))), k)),
      isf: (q) => expm1(div(neg(log(q)), k)),
      mean: () => exists(1, div(1, sub(k, 1))),
      variance: () => exists(2, div(k, mul(square(sub(k, 1)), sub(k, 2)))),
      mode: () => asTensor(0),
      entropy: () => sub(add(1, div(1, k)), log(k)),
    },
    mu,
    s,
  )
}

/**
 * The power law on [0, 1] (scipy.stats.powerlaw): F(z) = z^a, a beta with b = 1.
 *
 * @param a - Exponent (positive).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution on [loc, loc + scale].
 * @concept distributions
 * @index distribution Power-function distribution on an interval.
 * @example
 * ```ts
 * import { powerLaw } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(powerLaw(2).cdf(0.5)) // => 0.25
 * ```
 */
export function powerLaw(a: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const k = shapeParam('powerLaw', 'a', a)
  const [mu, s] = spread(loc, scale, 'powerLaw')
  return locationScale(
    {
      name: 'powerLaw',
      params: { a: k },
      low: 0,
      high: 1,
      logProb: (z) => add(log(k), mul(sub(k, 1), log(z))),
      cdf: (z) => pow(z, k),
      sf: (z) => neg(expm1(mul(k, log(z)))),
      ppf: (q) => pow(q, div(1, k)),
      isf: (q) => exp(div(log1p(neg(q)), k)),
      mean: () => div(k, add(k, 1)),
      variance: () => div(k, mul(add(k, 2), square(add(k, 1)))),
      mode: () => where(greater(k, 1), 1, 0),
      entropy: () => sub(sub(1, div(1, k)), log(k)),
    },
    mu,
    s,
  )
}
