/**
 * The likelihoods of the stochastic variational Gaussian process, as a table of options: a Gaussian one whose expected
 * log likelihood under a Gaussian marginal of the latent function is closed form, and Bernoulli (probit or logit), Poisson
 * (log link), Student-t and cumulative-probit ordinal ones, whose expectation is taken by Gauss-Hermite quadrature over the
 * one-dimensional marginal of each data point (Hensman, Matthews and Ghahramani 2015). Each option carries the parameters it
 * learns (the noise variance, the scale, the cut points) as unconstrained tensors, the log probability of an observation
 * given latent values, and the mean and variance of an observation given a latent value, from which the predictive
 * distribution of a new observation is integrated.
 */

import { OmaiError } from '../base/index.ts'
import { poisson, studentT } from '../dists/index.ts'
import { gaussHermite, type QuadratureRule } from '../numerics/quadrature/index.ts'
import { logIntervalProbability, logNdtr, ndtr, softplus } from '../numerics/special/index.ts'
import {
  choice,
  completeOption,
  defaults,
  dict,
  int,
  type ModeConfig,
  type Option,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  add,
  concat,
  cumsum,
  div,
  equal,
  exp,
  expandDims,
  full,
  log,
  matmul,
  maximum,
  mul,
  neg,
  reshape,
  sigmoid,
  sliceAxis,
  sqrt,
  square,
  sub,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'

/** The parameters a likelihood learns, by name, on the unconstrained scale (the noise variance is `logVariance`). */
export type SvgpLikelihoodParams = Readonly<Record<string, Value>>

/** What an option of {@link svgpLikelihoods} is, beside its name. */
export interface SvgpLikelihoodProperties {
  /** Whether the expected log likelihood under a Gaussian marginal has a closed form (otherwise quadrature). */
  readonly closedForm: boolean
  /** Whether the observations are counts or categories (otherwise real numbers). */
  readonly discrete: boolean
}

/**
 * A likelihood p(y | f) of one observation given its latent value, with the parameters it learns. The functions are
 * differentiable in the latent values and in the parameters.
 */
export interface SvgpLikelihood {
  readonly name: string
  readonly properties: SvgpLikelihoodProperties
  /** The starting values of the learned parameters (unconstrained); empty for a likelihood with none. */
  initial(): Record<string, Tensor>
  /** The learned parameters in natural units (`variance`, `scale`, `cutpoints`), for the tape and for reading. */
  natural(params: SvgpLikelihoodParams): Record<string, number[]>
  /** Refuses observations the likelihood cannot have (a label that is not 0 or 1, a negative count). */
  check(y: ArrayLike<number>): void
  /** log p(y_i | f_ij) for observations `y` `[b]` and latent values `f` `[b, q]`, `[b, q]`. */
  logProb(y: Value, f: Value, params: SvgpLikelihoodParams): Value
  /** The mean and variance of an observation given each latent value `f` (elementwise, the shape of `f`). */
  moments(f: Value, params: SvgpLikelihoodParams): { readonly mean: Value; readonly variance: Value }
  /** E over f ~ N(mean, variance) of log p(y | f) in closed form `[b]`, when there is one. */
  expectedLogLik?(y: Value, mean: Value, variance: Value, params: SvgpLikelihoodParams): Value
}

const TWO_PI_LOG = Math.log(2 * Math.PI)

/** The latent values `mean + sqrt(2 variance) x_k` `[b, q]` at the nodes of a Gauss-Hermite rule. */
function nodesFor(mean: Value, variance: Value, rule: QuadratureRule): Value {
  const spread = sqrt(maximum(mul(variance, 2), 1e-12))
  return add(expandDims(mean, 1), mul(expandDims(spread, 1), expandDims(rule.nodes, 0)))
}

/** sum_k w_k g_k / sqrt(pi) over the nodes `[b, q]`, `[b]`: the Gauss-Hermite expectation under a Gaussian. */
function quadrature(g: Value, rule: QuadratureRule): Value {
  const q = rule.nodes.shape[0] ?? 0
  return reshape(matmul(g, reshape(mul(rule.weights, 1 / Math.sqrt(Math.PI)), [q, 1])), [-1])
}

/**
 * The expected log likelihood E[log p(y | f)] of each observation under f ~ N(mean, variance): closed form for the
 * Gaussian likelihood, Gauss-Hermite quadrature over the marginal otherwise.
 *
 * @param likelihood - The likelihood.
 * @param y - The observations `[b]`.
 * @param mean - The means of the latent marginals `[b]`.
 * @param variance - Their variances `[b]`.
 * @param params - The likelihood's parameters.
 * @param rule - The Gauss-Hermite rule (from `gaussHermite`) for the likelihoods without a closed form.
 * @returns The expectation per observation `[b]`, differentiable in all the arguments.
 * @concept sparse-gaussian-processes
 * @reference J. Hensman, A. G. de G. Matthews and Z. Ghahramani, Scalable variational Gaussian process classification (AISTATS 2015).
 * @example
 * ```ts
 * import { expectedLogLik, svgpLikelihoods } from 'omai-engine/gp'
 * import { gaussHermite } from 'omai-engine/numerics/quadrature'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const lik = svgpLikelihoods.make({ kind: 'bernoulli', link: 'probit' })
 * const e = expectedLogLik(lik, tensor([1]), tensor([0]), tensor([0]), lik.initial(), gaussHermite(20))
 * Math.abs(toFlat(e)[0] - Math.log(0.5)) < 1e-9 // => true
 * ```
 */
export function expectedLogLik(
  likelihood: SvgpLikelihood,
  y: Value,
  mean: Value,
  variance: Value,
  params: SvgpLikelihoodParams,
  rule: QuadratureRule,
): Value {
  if (likelihood.expectedLogLik !== undefined) return likelihood.expectedLogLik(y, mean, variance, params)
  return quadrature(likelihood.logProb(y, nodesFor(mean, variance, rule), params), rule)
}

/**
 * The mean and variance of a new observation whose latent value is f ~ N(mean, variance): the law of total variance over
 * the likelihood's own moments, integrated by Gauss-Hermite quadrature (exact for the Gaussian likelihood).
 *
 * @param likelihood - The likelihood.
 * @param mean - The means of the latent marginals `[b]`.
 * @param variance - Their variances `[b]`.
 * @param params - The likelihood's parameters.
 * @param rule - The Gauss-Hermite rule.
 * @returns The mean and variance of the observation `[b]` each.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { observationMoments, svgpLikelihoods } from 'omai-engine/gp'
 * import { gaussHermite } from 'omai-engine/numerics/quadrature'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const lik = svgpLikelihoods.make({ kind: 'gaussian', noise: 0.5 })
 * const m = observationMoments(lik, tensor([1]), tensor([0.25]), lik.initial(), gaussHermite(5))
 * [toFlat(m.mean)[0], Math.round(toFlat(m.variance)[0] * 1e9) / 1e9] // => [1, 0.75]
 * ```
 */
export function observationMoments(
  likelihood: SvgpLikelihood,
  mean: Value,
  variance: Value,
  params: SvgpLikelihoodParams,
  rule: QuadratureRule,
): { readonly mean: Value; readonly variance: Value } {
  const m = likelihood.moments(nodesFor(mean, variance, rule), params)
  const average = quadrature(m.mean, rule)
  const second = quadrature(add(m.variance, square(m.mean)), rule)
  return { mean: average, variance: sub(second, square(average)) }
}

const scalarOf = (name: string, v: SvgpLikelihoodParams): Value => {
  const x = v[name]
  if (x === undefined) throw new OmaiError('value', `svgp likelihood: the parameter ${name} is missing`)
  return x
}

const checkAll = (y: ArrayLike<number>, ok: (v: number) => boolean, what: string): void => {
  for (let i = 0; i < y.length; i++)
    if (!ok(y[i] as number)) throw new OmaiError('value', `svgp likelihood: ${what}, got ${String(y[i])} at ${i}`)
}

const finite = (y: ArrayLike<number>): void => checkAll(y, Number.isFinite, 'observations must be finite')

function gaussian(noise: number): SvgpLikelihood {
  return {
    name: 'gaussian',
    properties: { closedForm: true, discrete: false },
    initial: () => ({ logVariance: tensor(Math.log(noise)) }),
    natural: (p) => ({ variance: [Math.exp(toFlat(scalarOf('logVariance', p))[0] as number)] }),
    check: finite,
    logProb: (y, f, p) => {
      const variance = exp(scalarOf('logVariance', p))
      return mul(add(div(square(sub(expandDims(y, 1), f)), variance), add(log(variance), TWO_PI_LOG)), -0.5)
    },
    moments: (f, p) => ({ mean: f, variance: add(mul(f, 0), exp(scalarOf('logVariance', p))) }),
    expectedLogLik: (y, mean, variance, p) => {
      const s2 = exp(scalarOf('logVariance', p))
      return mul(add(add(div(add(square(sub(y, mean)), variance), s2), log(s2)), TWO_PI_LOG), -0.5)
    },
  }
}

function bernoulli(link: 'probit' | 'logit'): SvgpLikelihood {
  const sign = (y: Value): Value => expandDims(sub(mul(y, 2), 1), 1)
  const probability = (f: Value): Value => (link === 'probit' ? ndtr(f) : sigmoid(f))
  return {
    name: `bernoulli-${link}`,
    properties: { closedForm: false, discrete: true },
    initial: () => ({}),
    natural: () => ({}),
    check: (y) => checkAll(y, (v) => v === 0 || v === 1, 'labels must be 0 or 1'),
    logProb: (y, f) => {
      const z = mul(sign(y), f)
      return link === 'probit' ? logNdtr(z) : neg(softplus(neg(z)))
    },
    moments: (f) => {
      const p = probability(f)
      return { mean: p, variance: mul(p, sub(1, p)) }
    },
  }
}

function poissonLikelihood(): SvgpLikelihood {
  return {
    name: 'poisson',
    properties: { closedForm: false, discrete: true },
    initial: () => ({}),
    natural: () => ({}),
    check: (y) => checkAll(y, (v) => Number.isInteger(v) && v >= 0, 'counts must be non-negative integers'),
    logProb: (y, f) => poisson(exp(f)).logProb(expandDims(y, 1)),
    moments: (f) => ({ mean: exp(f), variance: exp(f) }),
  }
}

function studentTLikelihood(df: number, scale: number): SvgpLikelihood {
  return {
    name: 'student-t',
    properties: { closedForm: false, discrete: false },
    initial: () => ({ logScale: tensor(Math.log(scale)) }),
    natural: (p) => ({ scale: [Math.exp(toFlat(scalarOf('logScale', p))[0] as number)] }),
    check: finite,
    logProb: (y, f, p) => studentT(df, f, exp(scalarOf('logScale', p))).logProb(expandDims(y, 1)),
    moments: (f, p) => ({
      mean: f,
      variance: add(mul(f, 0), df > 2 ? mul(square(exp(scalarOf('logScale', p))), df / (df - 2)) : Infinity),
    }),
  }
}

function ordinalLikelihood(levels: number): SvgpLikelihood {
  const cutpoints = (p: SvgpLikelihoodParams): Value =>
    cumsum(concat([reshape(scalarOf('cut0', p), [1]), exp(scalarOf('logGaps', p))]))
  const cut = (c: Value, k: number): Value => sliceAxis(c, 0, k, k + 1)
  // log P(y = k | f) for each category: the cumulative probit, P(y <= k) = Phi(c_k - f).
  const logProbs = (f: Value, p: SvgpLikelihoodParams): Value[] => {
    const c = cutpoints(p)
    return Array.from({ length: levels }, (_, k) => {
      if (k === 0) return logNdtr(sub(cut(c, 0), f))
      if (k === levels - 1) return logNdtr(sub(f, cut(c, levels - 2)))
      return logIntervalProbability(sub(cut(c, k - 1), f), sub(cut(c, k), f))
    })
  }
  return {
    name: 'ordinal-probit',
    properties: { closedForm: false, discrete: true },
    initial: () => ({ cut0: tensor(-(levels - 2) / 2), logGaps: zeros([levels - 2]) }),
    natural: (p) => ({ cutpoints: Array.from(toFlat(cutpoints(p))) }),
    check: (y) =>
      checkAll(
        y,
        (v) => Number.isInteger(v) && v >= 0 && v < levels,
        `categories must be integers in 0 to ${levels - 1}`,
      ),
    logProb: (y, f, p) => {
      const target = expandDims(y, 1)
      return logProbs(f, p).reduce<Value>(
        (total, lp, k) => add(total, where(equal(target, k), lp, full(lp.shape, 0))),
        full(f.shape, 0),
      )
    },
    moments: (f, p) => {
      const probs = logProbs(f, p).map((lp) => exp(lp))
      const mean = probs.reduce<Value>((a, pk, k) => add(a, mul(pk, k)), full(f.shape, 0))
      const second = probs.reduce<Value>((a, pk, k) => add(a, mul(pk, k * k)), full(f.shape, 0))
      return { mean, variance: sub(second, square(mean)) }
    },
  }
}

const option = (
  properties: SvgpLikelihoodProperties,
  description: string,
  space: Option<SvgpLikelihood, SvgpLikelihoodProperties>['space'],
  make: Option<SvgpLikelihood, SvgpLikelihoodProperties>['make'],
): Option<SvgpLikelihood, SvgpLikelihoodProperties> => ({
  description,
  space,
  properties,
  // A configuration that names only some knobs gets the others' defaults.
  make: (k) => make({ ...(defaults(space) as ModeConfig), ...k }),
})

/**
 * The likelihoods of the variational Gaussian process as one slot: `gaussian` (a learned noise variance, closed-form
 * expectation), `bernoulli` (probit or logit link), `poisson` (log link), `studentT` (a learned scale, fixed degrees of
 * freedom) and `ordinal` (the cumulative probit with learned cut points, categories 0 to `levels - 1`).
 *
 * @index table Likelihoods of the variational GP: Gaussian, Bernoulli, Poisson, Student-t, ordinal.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpLikelihoods } from 'omai-engine/gp'
 * svgpLikelihoods.names // => ['gaussian', 'bernoulli', 'poisson', 'studentT', 'ordinal']
 * svgpLikelihoods.make({ kind: 'poisson' }).properties.discrete // => true
 * ```
 */
export const svgpLikelihoods: OptionTable<SvgpLikelihood, SvgpLikelihoodProperties> = optionTable(
  {
    gaussian: option(
      { closedForm: true, discrete: false },
      'a Gaussian observation of the latent function with a learned noise variance (the expectation is closed form)',
      dict({ noise: real(1e-6, 1e3, { log: true, default: 0.1, label: 'starting noise variance' }) }),
      (k) => gaussian(k['noise'] as number),
    ),
    bernoulli: option(
      { closedForm: false, discrete: true },
      'a binary label, the probit or logistic function of the latent function',
      dict({ link: choice(['probit', 'logit'], { default: 'probit', label: 'link' }) }),
      (k) => bernoulli(k['link'] === 'logit' ? 'logit' : 'probit'),
    ),
    poisson: option(
      { closedForm: false, discrete: true },
      'a count with the exponential of the latent function as its rate',
      dict({}),
      () => poissonLikelihood(),
    ),
    studentT: option(
      { closedForm: false, discrete: false },
      'a heavy-tailed observation: Student-t about the latent function, learned scale, fixed degrees of freedom',
      dict({
        df: real(1, 100, { log: true, default: 4, label: 'degrees of freedom' }),
        scale: real(1e-3, 1e3, { log: true, default: 1, label: 'starting scale' }),
      }),
      (k) => studentTLikelihood(k['df'] as number, k['scale'] as number),
    ),
    ordinal: option(
      { closedForm: false, discrete: true },
      'an ordered category, the cumulative probit of the latent function with learned cut points',
      dict({ levels: int(3, 20, { default: 3, label: 'categories' }) }),
      (k) => ordinalLikelihood(k['levels'] as number),
    ),
  },
  { default: 'gaussian', label: 'likelihood' },
)

/**
 * A configuration of {@link svgpLikelihoods} with the knobs it leaves out at their defaults: the whole value that a
 * method's configuration check requires (`{ kind: 'bernoulli' }` becomes `{ link: 'probit', kind: 'bernoulli' }`).
 *
 * @param config - A configuration naming the likelihood and, optionally, some of its knobs.
 * @returns The whole configuration.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpLikelihoodConfig } from 'omai-engine/gp'
 * svgpLikelihoodConfig({ kind: 'studentT', df: 3 }) // => { df: 3, scale: 1, kind: 'studentT' }
 * ```
 */
export function svgpLikelihoodConfig(config: SpaceValue): SpaceValue {
  return completeOption(svgpLikelihoods, config)
}

/**
 * A Gauss-Hermite rule for the expectations of the bound.
 *
 * @param points - The number of nodes (default 20).
 * @returns The rule for the weight exp(-x^2), as `gaussHermite` gives it.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpQuadrature } from 'omai-engine/gp'
 * svgpQuadrature(7).nodes.shape // => [7]
 * ```
 */
export function svgpQuadrature(points = 20): QuadratureRule {
  if (!Number.isInteger(points) || points < 1)
    throw new OmaiError('value', `svgpQuadrature: need points >= 1, got ${points}`)
  return gaussHermite(points)
}
