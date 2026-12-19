/**
 * Laws of particular shapes, as scipy.stats with its `loc` and `scale`: the arcsine and semicircle on an interval, the
 * double Weibull and generalised normal on the line, the generalised logistic, the exponentially modified normal, the
 * one-sided Lévy laws, the normal-inverse Gaussian, Tukey's lambda, the wrapped Cauchy on the circle and the continuous
 * Bernoulli of variational autoencoders (torch.distributions.ContinuousBernoulli).
 */

import { EULER_GAMMA, LOG_2PI } from '../../base/index.ts'
import {
  betaincinv,
  digamma,
  erf,
  erfc,
  erfcinv,
  erfinv,
  gamma as gammaFn,
  gammaincc,
  gammainccinv,
  kve,
  lgamma,
  log1mexp,
  log1pexp,
  logNdtr,
  ndtr,
  polygamma,
} from '../../numerics/special/index.ts'
import { exponential as exponentialNoise, foldIn, normal as normalNoise } from '../../random/index.ts'
import {
  abs,
  add,
  arcsin,
  arctan,
  asTensor,
  broadcastShapes,
  cos,
  div,
  equal,
  exp,
  expm1,
  greater,
  greaterEqual,
  less,
  log,
  log1p,
  logicalAnd,
  mul,
  neg,
  pow,
  promoteFloat,
  sigmoid,
  sin,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  tan,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { locationScale } from '../_location-scale.ts'
import {
  concreteTwin,
  integrate,
  numericEntropy,
  numericMode,
  numericMoments,
  numericPpf,
  polishIsf,
  quantileEntropy,
} from '../_numeric.ts'
import { batchShapeOf, type Distribution, defineDistribution, validateParams } from '../distribution.ts'
import { inverseGaussian } from './gamma.ts'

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

const constant = (v: number) => (): Value => asTensor(v)

/**
 * The arcsine distribution on [loc, loc + scale] (scipy.stats.arcsine), a beta with both shapes a half: where a random
 * walk last crossed zero.
 *
 * @param loc - Lower end.
 * @param scale - Width (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Arcsine distribution on an interval.
 * @example
 * ```ts
 * import { arcsine } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(arcsine().variance()) // => 0.125
 * ```
 */
export function arcsine(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'arcsine')
  const cdf = (z: Value): Value => mul(arcsin(sqrt(z)), 2 / Math.PI)
  return locationScale(
    {
      name: 'arcsine',
      params: {},
      low: 0,
      high: 1,
      logProb: (z) => sub(-Math.log(Math.PI), mul(add(log(z), log1p(neg(z))), 0.5)),
      cdf,
      sf: (z) => cdf(sub(1, z)),
      ppf: (q) => square(sin(mul(q, Math.PI / 2))),
      isf: (q) => square(cos(mul(q, Math.PI / 2))),
      mean: constant(0.5),
      variance: constant(0.125),
      mode: constant(0),
      entropy: constant(Math.log(Math.PI / 4)),
    },
    mu,
    s,
  )
}

/**
 * The semicircle law on [loc - scale, loc + scale] (scipy.stats.semicircular), the limit of the eigenvalues of a large
 * random symmetric matrix.
 *
 * @param loc - Centre.
 * @param scale - Radius (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Wigner semicircle distribution.
 * @example
 * ```ts
 * import { semicircular } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(semicircular().cdf(0)) // => 0.5
 * ```
 */
export function semicircular(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'semicircular')
  const cdf = (z: Value): Value => add(0.5, div(add(mul(z, sqrt(sub(1, square(z)))), arcsin(z)), Math.PI))
  const quantile = (q: Value): Value => sub(mul(betaincinv(1.5, 1.5, q), 2), 1)
  return locationScale(
    {
      name: 'semicircular',
      params: {},
      low: -1,
      high: 1,
      logProb: (z) => add(Math.log(2 / Math.PI), mul(log1p(neg(square(z))), 0.5)),
      cdf,
      sf: (z) => cdf(neg(z)),
      ppf: quantile,
      isf: (q) => neg(quantile(q)),
      mean: constant(0),
      variance: constant(0.25),
      mode: constant(0),
      entropy: constant(Math.log(Math.PI) - 0.5),
    },
    mu,
    s,
  )
}

/**
 * The double Weibull distribution (scipy.stats.dweibull): a Weibull given a random sign.
 *
 * @param c - Shape (positive; 1 gives a Laplace).
 * @param loc - Centre.
 * @param scale - Scale (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Double Weibull distribution.
 * @example
 * ```ts
 * import { doubleWeibull } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(doubleWeibull(2).variance()) // => 1
 * ```
 */
export function doubleWeibull(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const k = shapeParam('doubleWeibull', 'c', c)
  const [mu, s] = spread(loc, scale, 'doubleWeibull')
  const half = (z: Value): Value => mul(exp(neg(pow(abs(z), k))), 0.5)
  const cdf = (z: Value): Value => where(less(z, 0), half(z), sub(1, half(z)))
  const quantile = (q: Value): Value => {
    const low = less(q, 0.5)
    const tail = where(low, q, sub(1, q))
    const size = pow(neg(log(mul(tail, 2))), div(1, k))
    return where(low, neg(size), size)
  }
  return locationScale(
    {
      name: 'doubleWeibull',
      params: { c: k },
      logProb: (z) => sub(add(log(div(k, 2)), mul(sub(k, 1), log(abs(z)))), pow(abs(z), k)),
      cdf,
      sf: (z) => cdf(neg(z)),
      ppf: quantile,
      isf: (q) => neg(quantile(q)),
      mean: constant(0),
      variance: () => gammaFn(add(1, div(2, k))),
      mode: () => where(greater(k, 1), pow(where(greater(k, 1), div(sub(k, 1), k), 1), div(1, k)), 0),
      entropy: () => add(sub(mul(EULER_GAMMA, sub(1, div(1, k))), log(k)), 1 + Math.LN2),
    },
    mu,
    s,
  )
}

/**
 * The generalised normal (exponential power) distribution (scipy.stats.gennorm): density proportional to
 * exp(-|z|^beta); beta = 1 is a Laplace, 2 a normal with variance a half.
 *
 * @param beta - Shape (positive).
 * @param loc - Centre.
 * @param scale - Scale (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Generalised normal (exponential power) distribution.
 * @example
 * ```ts
 * import { generalisedNormal } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(generalisedNormal(2).variance()) // => 0.5
 * ```
 */
export function generalisedNormal(beta: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const b = shapeParam('generalisedNormal', 'beta', beta)
  const [mu, s] = spread(loc, scale, 'generalisedNormal')
  const a = div(1, b)
  const power = (z: Value): Value => pow(abs(z), b)
  const cdf = (z: Value): Value => {
    const tail = mul(gammaincc(a, power(z)), 0.5)
    return where(less(z, 0), tail, sub(1, tail))
  }
  const quantile = (q: Value): Value => {
    const low = less(q, 0.5)
    const tail = where(low, q, sub(1, q))
    const size = pow(gammainccinv(a, mul(tail, 2)), a)
    return where(low, neg(size), size)
  }
  return locationScale(
    {
      name: 'generalisedNormal',
      params: { beta: b },
      logProb: (z) => sub(sub(log(div(b, 2)), lgamma(a)), power(z)),
      cdf,
      sf: (z) => cdf(neg(z)),
      ppf: quantile,
      isf: (q) => neg(quantile(q)),
      mean: constant(0),
      variance: () => exp(sub(lgamma(mul(a, 3)), lgamma(a))),
      mode: constant(0),
      entropy: () => add(sub(a, log(div(b, 2))), lgamma(a)),
    },
    mu,
    s,
  )
}

/**
 * The generalised (type I) logistic distribution (scipy.stats.genlogistic): F(z) = (1 + e^-z)^-c, skewed unless c = 1.
 *
 * @param c - Shape (positive).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Generalised logistic distribution, skewed by one shape.
 * @example
 * ```ts
 * import { generalisedLogistic } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(generalisedLogistic(3).cdf(0)) // => 0.125
 * ```
 */
export function generalisedLogistic(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const k = shapeParam('generalisedLogistic', 'c', c)
  const [mu, s] = spread(loc, scale, 'generalisedLogistic')
  const logCdf = (z: Value): Value => mul(neg(k), log1pexp(neg(z)))
  return locationScale(
    {
      name: 'generalisedLogistic',
      params: { c: k },
      logProb: (z) => sub(sub(log(k), z), mul(add(k, 1), log1pexp(neg(z)))),
      cdf: (z) => exp(logCdf(z)),
      sf: (z) => neg(expm1(logCdf(z))),
      logCdf,
      logSf: (z) => log1mexp(logCdf(z)),
      ppf: (q) => neg(log(expm1(div(neg(log(q)), k)))),
      isf: (q) => neg(log(expm1(div(neg(log1p(neg(q))), k)))),
      mean: () => add(digamma(k), EULER_GAMMA),
      variance: () => add(polygamma(1, k), (Math.PI * Math.PI) / 6),
      mode: () => log(k),
      entropy: () => add(sub(digamma(add(k, 1)), log(k)), EULER_GAMMA + 1),
    },
    mu,
    s,
  )
}

/**
 * The exponentially modified normal (scipy.stats.exponnorm): a standard normal plus an independent exponential with mean
 * K, as reaction times often look.
 *
 * @param k - Mean of the exponential part, in units of the scale (positive).
 * @param loc - Location of the normal part.
 * @param scale - Standard deviation of the normal part (positive).
 * @returns The distribution; quantiles, entropy and mode are numerical.
 * @concept distributions
 * @index distribution Exponentially modified normal (ex-Gaussian).
 * @example
 * ```ts
 * import { exponentiallyModifiedNormal } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(exponentiallyModifiedNormal(2).mean()) // => 2
 * ```
 */
export function exponentiallyModifiedNormal(k: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const rate = shapeParam('exponentiallyModifiedNormal', 'k', k)
  const [mu, s] = spread(loc, scale, 'exponentiallyModifiedNormal')
  // The exponential part's mass moved past z: exp(1 / (2 k^2) - z / k) Phi(z - 1 / k).
  const shifted = (z: Value): Value => add(sub(div(0.5, square(rate)), div(z, rate)), logNdtr(sub(z, div(1, rate))))
  const logPdf = (z: Value): Value => sub(shifted(z), log(rate))
  const cdf = (z: Value): Value => sub(ndtr(z), exp(shifted(z)))
  const sf = (z: Value): Value => add(ndtr(neg(z)), exp(shifted(z)))
  const variance = (): Value => add(1, square(rate))
  const standard = (): Distribution =>
    defineDistribution({
      name: 'exponentiallyModifiedNormal',
      params: { k: rate },
      support: { kind: 'real' },
      batchShape: rate.shape,
      logProb: logPdf,
      cdf,
      sf,
      mean: () => rate,
      variance,
      mode: () => asTensor(0),
      entropy: () => asTensor(0),
    })
  const concrete = concreteTwin([rate], (a) => exponentiallyModifiedNormal(a as Tensor))
  const quantile = (q: Value): Value => numericPpf(standard(), concrete, q)
  return locationScale(
    {
      name: 'exponentiallyModifiedNormal',
      params: { k: rate },
      logProb: logPdf,
      cdf,
      sf,
      ppf: quantile,
      isf: (q) => polishIsf(quantile(sub(1, q)), q, sf, logPdf),
      draw: (key, full) => add(normalNoise(foldIn(key, 0), full), mul(exponentialNoise(foldIn(key, 1), full), rate)),
      mean: () => rate,
      variance,
      mode: () => numericMode(standard(), concrete, -3, add(rate, 3)),
      entropy: () => quantileEntropy(logPdf, quantile, (q) => quantile(sub(1, q)), rate.shape.length),
    },
    mu,
    s,
  )
}

const LEVY_ENTROPY = (1 + 3 * EULER_GAMMA + Math.log(16 * Math.PI)) / 2
const levyLogPdf = (z: Value): Value => sub(sub(mul(-0.5, LOG_2PI), mul(log(z), 1.5)), div(0.5, z))
const levyRoot = (z: Value): Value => sqrt(div(0.5, z))

/**
 * The Lévy distribution (scipy.stats.levy), the time a Brownian motion first reaches a level: stable with tail index a
 * half, so it has no mean.
 *
 * @param loc - Lower end.
 * @param scale - Scale (positive).
 * @returns The distribution on (loc, inf).
 * @concept distributions
 * @index distribution Lévy first-passage-time distribution.
 * @example
 * ```ts
 * import { levy } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(levy().mean()) // => Infinity
 * ```
 */
export function levy(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'levy')
  return locationScale(
    {
      name: 'levy',
      params: {},
      low: 0,
      logProb: levyLogPdf,
      cdf: (z) => erfc(levyRoot(z)),
      sf: (z) => erf(levyRoot(z)),
      ppf: (q) => div(0.5, square(erfcinv(q))),
      isf: (q) => div(0.5, square(erfinv(q))),
      mean: constant(Number.POSITIVE_INFINITY),
      variance: constant(Number.POSITIVE_INFINITY),
      mode: constant(1 / 3),
      entropy: constant(LEVY_ENTROPY),
    },
    mu,
    s,
  )
}

/**
 * The Lévy distribution reflected (scipy.stats.levy_l), with its heavy tail to the left.
 *
 * @param loc - Upper end.
 * @param scale - Scale (positive).
 * @returns The distribution on (-inf, loc).
 * @concept distributions
 * @index distribution Left-skewed Lévy distribution.
 * @example
 * ```ts
 * import { leftLevy } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(leftLevy().mean()) // => -Infinity
 * ```
 */
export function leftLevy(loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [mu, s] = spread(loc, scale, 'leftLevy')
  return locationScale(
    {
      name: 'leftLevy',
      params: {},
      high: 0,
      logProb: (z) => levyLogPdf(neg(z)),
      cdf: (z) => erf(levyRoot(neg(z))),
      sf: (z) => erfc(levyRoot(neg(z))),
      ppf: (q) => div(-0.5, square(erfinv(q))),
      isf: (q) => div(-0.5, square(erfcinv(q))),
      mean: constant(Number.NEGATIVE_INFINITY),
      variance: constant(Number.POSITIVE_INFINITY),
      mode: constant(-1 / 3),
      entropy: constant(LEVY_ENTROPY),
    },
    mu,
    s,
  )
}

/**
 * The normal-inverse Gaussian distribution (scipy.stats.norminvgauss): a normal whose mean and variance are moved by an
 * inverse Gaussian, with heavier tails than the normal and skew set by b.
 *
 * @param a - Tail heaviness (positive).
 * @param b - Asymmetry, with |b| < a.
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution; the CDF and entropy integrate the density, quantiles and mode are numerical.
 * @throws OmaiError with code `value` when |b| is not below a.
 * @concept distributions
 * @index distribution Normal-inverse Gaussian distribution.
 * @example
 * ```ts
 * import { normalInverseGaussian } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(normalInverseGaussian(2, 0).cdf(0)) - 0.5) < 1e-12 // => true
 * ```
 */
export function normalInverseGaussian(
  a: TensorLike,
  b: TensorLike,
  loc: TensorLike = 0,
  scale: TensorLike = 1,
): Distribution {
  const alpha = shapeParam('normalInverseGaussian', 'a', a)
  const [beta] = promoteFloat(b) as [Value]
  validateParams('normalInverseGaussian', { b: [beta, 'finite'] })
  const gap = sub(square(alpha), square(beta))
  validateParams('normalInverseGaussian', { 'a^2 - b^2': [gap, 'positive'] })
  const [mu, s] = spread(loc, scale, 'normalInverseGaussian')
  const root = sqrt(gap)
  const logPdf = (z: Value): Value => {
    const r = sqrt(add(1, square(z)))
    const ar = mul(alpha, r)
    // log K1(x) = log kve(1, x) - x.
    const bessel = sub(log(kve(1, ar)), ar)
    return add(add(sub(add(log(alpha), bessel), add(log(r), Math.log(Math.PI))), root), mul(beta, z))
  }
  const mean = div(beta, root)
  const variance = div(square(alpha), pow(root, 3))
  const sd = sqrt(variance)
  const shapes = batchShapeOf(alpha, beta)
  // The mass beyond z on the side away from the mean, integrating outwards from z; the other side is its complement.
  const beyond = (z: Value): { left: Value; mass: Value } => {
    const batch = broadcastShapes(z.shape, shapes)
    const at = add(z, zeros(batch))
    const left = less(at, mean)
    const way = where(left, -1, 1)
    const density = (t: Value): Value => exp(logPdf(add(at, mul(t, way))))
    return { left, mass: integrate(density, { kind: 'halfLine', low: 0, scale: sd }, batch.length) }
  }
  const cdf = (z: Value): Value => {
    const { left, mass } = beyond(z)
    return where(left, mass, sub(1, mass))
  }
  const sf = (z: Value): Value => {
    const { left, mass } = beyond(z)
    return where(left, sub(1, mass), mass)
  }
  const standard = (): Distribution =>
    defineDistribution({
      name: 'normalInverseGaussian',
      params: { a: alpha, b: beta },
      support: { kind: 'real' },
      batchShape: shapes,
      logProb: logPdf,
      cdf,
      sf,
      mean: () => mean,
      variance: () => variance,
      mode: () => asTensor(0),
      entropy: () => asTensor(0),
    })
  const concrete = concreteTwin([alpha, beta], (x, y) => normalInverseGaussian(x as Tensor, y as Tensor))
  const quantile = (q: Value): Value => numericPpf(standard(), concrete, q)
  return locationScale(
    {
      name: 'normalInverseGaussian',
      params: { a: alpha, b: beta },
      logProb: logPdf,
      cdf,
      sf,
      ppf: quantile,
      isf: (q) => quantile(sub(1, q)),
      draw: (key, full) => {
        // V inverse Gaussian with mean 1 / root and shape 1, then b V + sqrt(V) Z.
        const v = inverseGaussian(div(add(zeros(shapes), 1), root), 1).rsample(
          foldIn(key, 0),
          full.slice(0, full.length - shapes.length),
        )
        return add(mul(beta, v), mul(sqrt(v), normalNoise(foldIn(key, 1), full)))
      },
      mean: () => mean,
      variance: () => variance,
      mode: () => numericMode(standard(), concrete, sub(mean, mul(sd, 3)), add(mean, mul(sd, 3))),
      entropy: () => numericEntropy(standard(), { kind: 'real', center: mean, scale: sd }),
    },
    mu,
    s,
  )
}

/**
 * Tukey's lambda distribution (scipy.stats.tukeylambda), defined by its quantile function (q^lambda - (1 - q)^lambda) /
 * lambda: logistic at 0, near normal at 0.14, uniform at 1; bounded for positive lambda.
 *
 * @param lambda - Shape (real).
 * @param loc - Location.
 * @param scale - Scale (positive).
 * @returns The distribution; the CDF and density invert the quantile function numerically.
 * @concept distributions
 * @index distribution Tukey lambda distribution, defined by its quantiles.
 * @example
 * ```ts
 * import { tukeyLambda } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(tukeyLambda(0).cdf(0)) // => 0.5
 * ```
 */
export function tukeyLambda(lambda: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [lam] = promoteFloat(lambda) as [Value]
  validateParams('tukeyLambda', { lambda: [lam, 'finite'] })
  const [mu, s] = spread(loc, scale, 'tukeyLambda')
  // At zero the quantile function is its limit, the logit.
  const zero = equal(lam, 0)
  const power = where(zero, 1, lam)
  // (q^lambda - (1 - q)^lambda) / lambda as a difference of expm1s, which keeps every figure as lambda nears 0 (a
  // difference of powers cancels catastrophically below |lambda| = 1e-11).
  const quantile = (q: Value): Value =>
    where(
      zero,
      sub(log(q), log1p(neg(q))),
      div(sub(expm1(mul(power, log(q))), expm1(mul(power, log1p(neg(q))))), power),
    )
  // dQ/dq = q^(lambda - 1) + (1 - q)^(lambda - 1).
  const slope = (q: Value): Value => add(pow(q, sub(lam, 1)), pow(sub(1, q), sub(lam, 1)))
  // The probability whose quantile is z: bisection on its logit, which keeps relative accuracy in both tails.
  const probability = (z: Value): Value => {
    const batch = broadcastShapes(z.shape, lam.shape)
    let low: Value = add(zeros(batch), -745)
    let high: Value = add(zeros(batch), 745)
    for (let k = 0; k < 64; k++) {
      const middle = mul(add(low, high), 0.5)
      const below = less(quantile(sigmoid(middle)), z)
      low = where(below, middle, low)
      high = where(below, high, middle)
    }
    const p = sigmoid(mul(add(low, high), 0.5))
    // One Newton step written with the operations, so the result differentiates in z and lambda.
    const step = div(sub(quantile(p), z), slope(p))
    return where(greater(abs(step), 0), sub(p, step), p)
  }
  const bounded = greater(lam, 0)
  const edge = where(bounded, div(1, where(bounded, lam, 1)), Number.POSITIVE_INFINITY)
  const logPdf = (z: Value): Value =>
    where(greater(edge, abs(z)), neg(log(slope(probability(z)))), Number.NEGATIVE_INFINITY)
  const cdf = (z: Value): Value => where(greaterEqual(neg(edge), z), 0, where(greaterEqual(z, edge), 1, probability(z)))
  const variance = (): Value => {
    const exists = greater(lam, -0.5)
    const safe = where(exists, power, 1)
    const beta = exp(sub(mul(lgamma(add(safe, 1)), 2), lgamma(add(mul(safe, 2), 2))))
    const value = mul(div(2, square(safe)), sub(div(1, add(mul(safe, 2), 1)), beta))
    // Near 0 the closed form cancels (a difference of order lambda^2 over lambda^2): integrate Q(p)^2 instead.
    const small = less(abs(lam), 0.01)
    // Nodes that round onto 0 or 1 are left out: there Q is the bound -1/lambda, of no weight but huge near 0.
    const inside = (q: Value): Value => logicalAnd(greater(q, 0), less(q, 1))
    const integral = integrate(
      (q) => where(inside(q), square(quantile(q)), 0),
      { kind: 'finite', low: 0, high: 1 },
      lam.shape.length,
    )
    return where(zero, (Math.PI * Math.PI) / 3, where(small, integral, where(exists, value, Number.POSITIVE_INFINITY)))
  }
  return locationScale(
    {
      name: 'tukeyLambda',
      params: { lambda: lam },
      logProb: logPdf,
      cdf,
      sf: (z) => cdf(neg(z)),
      ppf: quantile,
      isf: (q) => neg(quantile(q)),
      mean: () => where(greater(lam, -1), 0, Number.NaN),
      variance,
      mode: constant(0),
      entropy: () => integrate((q) => log(slope(q)), { kind: 'finite', low: 0, high: 1 }, lam.shape.length),
    },
    mu,
    s,
  )
}

/**
 * The wrapped Cauchy distribution on [loc, loc + 2 pi scale] (scipy.stats.wrapcauchy): a Cauchy wound round the circle,
 * concentrated near loc as c nears one.
 *
 * @param c - Concentration, in [0, 1): 0 is the uniform law.
 * @param loc - Where the circle starts, the mode.
 * @param scale - Scale (positive).
 * @returns The distribution.
 * @concept distributions
 * @index distribution Wrapped Cauchy distribution on the circle.
 * @example
 * ```ts
 * import { wrappedCauchy } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(wrappedCauchy(0.5).cdf(Math.PI)) // => 0.5
 * ```
 */
export function wrappedCauchy(c: TensorLike, loc: TensorLike = 0, scale: TensorLike = 1): Distribution {
  const [r] = promoteFloat(c) as [Value]
  // 0 is the uniform law; at 1 the law is a point mass, with no density.
  validateParams('wrappedCauchy', { c: [r, 'nonNegative'], '1 - c': [sub(1, r), 'positive'] })
  const [mu, s] = spread(loc, scale, 'wrappedCauchy')
  const ratio = div(add(1, r), sub(1, r))
  const half = (z: Value): Value => div(arctan(mul(ratio, tan(mul(z, 0.5)))), Math.PI)
  const cdf = (z: Value): Value => where(less(z, Math.PI), half(z), sub(1, half(sub(2 * Math.PI, z))))
  const quantile = (q: Value): Value => {
    const low = less(q, 0.5)
    const tail = where(low, q, sub(1, q))
    const angle = mul(arctan(div(tan(mul(tail, Math.PI)), ratio)), 2)
    return where(low, angle, sub(2 * Math.PI, angle))
  }
  const logPdf = (z: Value): Value =>
    sub(sub(log1p(neg(square(r))), LOG_2PI), log(sub(add(1, square(r)), mul(mul(r, 2), cos(z)))))
  const standard = (): Distribution =>
    defineDistribution({
      name: 'wrappedCauchy',
      params: { c: r },
      support: { kind: 'interval', low: asTensor(0), high: asTensor(2 * Math.PI) },
      batchShape: r.shape,
      logProb: logPdf,
      mean: constant(Math.PI),
      variance: constant(0),
      mode: constant(0),
      entropy: constant(0),
    })
  return locationScale(
    {
      name: 'wrappedCauchy',
      params: { c: r },
      low: 0,
      high: 2 * Math.PI,
      logProb: logPdf,
      cdf,
      sf: (z) => cdf(sub(2 * Math.PI, z)),
      ppf: quantile,
      isf: (q) => quantile(sub(1, q)),
      mean: constant(Math.PI),
      variance: () => numericMoments(standard(), { kind: 'finite', low: 0, high: 2 * Math.PI }).variance,
      mode: constant(0),
      entropy: () => log(mul(2 * Math.PI, sub(1, square(r)))),
    },
    mu,
    s,
  )
}

/**
 * The continuous Bernoulli on [0, 1] (torch.distributions.ContinuousBernoulli; Loaiza-Ganem and Cunningham, 2019): the
 * properly normalised form of the Bernoulli likelihood when the data are not zeros and ones.
 *
 * @param probs - Parameter in (0, 1); a half gives the uniform.
 * @returns The distribution; `rsample` is its quantile function at uniform noise.
 * @concept distributions
 * @index distribution Continuous Bernoulli on the unit interval.
 * @example
 * ```ts
 * import { continuousBernoulli } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(continuousBernoulli(0.5).mean()) // => 0.5
 * ```
 */
export function continuousBernoulli(probs: TensorLike): Distribution {
  const p = shapeParam('continuousBernoulli', 'probs', probs)
  // Open at both ends, alike: at 0 and at 1 the law is a point mass, with no density.
  validateParams('continuousBernoulli', { probs: [p, 'openUnitInterval'] })
  // Near a half the closed forms are 0 / 0: series in x = probs - 1/2 take over (torch's).
  const x = sub(p, 0.5)
  const near = greater(0.001, abs(x))
  const q = where(near, 0.25, p)
  const x2 = square(x)
  const tilt = sub(log1p(neg(q)), log(q))
  // 2 atanh(1 - 2 p) = log((1 - p) / p).
  const logNorm = where(near, add(Math.LN2, mul(add(4 / 3, mul(x2, 104 / 45)), x2)), log(div(tilt, sub(1, mul(q, 2)))))
  const mean = (): Value =>
    where(near, add(0.5, mul(add(1 / 3, mul(x2, 16 / 45)), x)), add(div(q, sub(mul(q, 2), 1)), div(1, tilt)))
  const variance = (): Value =>
    where(
      near,
      sub(1 / 12, mul(sub(1 / 15, mul(x2, 128 / 945)), x2)),
      add(div(mul(q, sub(q, 1)), square(sub(1, mul(q, 2)))), div(1, square(tilt))),
    )
  const logPdf = (v: Value): Value => add(add(mul(v, log(p)), mul(sub(1, v), log1p(neg(p)))), logNorm)
  const cdf = (v: Value): Value =>
    where(
      near,
      // To first order in x the law is uniform tilted by 4 x (v - 1/2).
      add(v, mul(mul(mul(x, 2), v), sub(v, 1))),
      div(add(mul(pow(q, v), pow(sub(1, q), sub(1, v))), sub(q, 1)), sub(mul(q, 2), 1)),
    )
  const quantile = (u: Value): Value =>
    where(
      near,
      sub(u, mul(mul(mul(x, 2), u), sub(u, 1))),
      div(log1p(div(mul(u, sub(mul(q, 2), 1)), sub(1, q))), sub(log(q), log1p(neg(q)))),
    )
  return locationScale(
    {
      name: 'continuousBernoulli',
      params: { probs: p },
      low: 0,
      high: 1,
      logProb: logPdf,
      cdf,
      sf: (v) => sub(1, cdf(v)),
      ppf: quantile,
      isf: (u) => quantile(sub(1, u)),
      mean,
      variance,
      mode: () => where(greater(p, 0.5), 1, 0),
      entropy: () => neg(add(add(mul(mean(), log(p)), mul(sub(1, mean()), log1p(neg(p)))), logNorm)),
    },
    asTensor(0),
    asTensor(1),
  )
}
