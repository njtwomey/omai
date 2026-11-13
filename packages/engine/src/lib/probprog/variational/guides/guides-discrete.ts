/**
 * The automatic guide for models with discrete latent sites (`autoDiscrete`): mean field over every latent site, a normal on
 * the unconstrained scale for each continuous one (as `autoNormal`) and a distribution with learned parameters for each
 * discrete one. A Bernoulli site gets a Bernoulli with a learned logit per element, a categorical, a one-hot categorical or any
 * other finite integer site a categorical over its states with a learned logit per state and element, and a site on the
 * non-negative integers (a Poisson, a geometric, a negative binomial) a Poisson with a learned rate per element. The sites sit
 * inside the plates of the model's sites, so a subsampled plate subsamples the logits. The discrete draws have no
 * reparameterised sampler: the estimators that fit this guide are the score-function ones (with baselines), the one that
 * enumerates the cells, the multi-sample one with the leave-one-out baseline (VIMCO) and the two that relax the sites
 * (Concrete, straight-through). Until this guide a discrete site of the model that the estimator did not sum out had to be
 * given a guide by hand, and a site on the unbounded integers was refused outright.
 */

import { OmaiError } from '../../../base/index.ts'
import {
  bernoulli,
  categorical,
  type Distribution,
  defineDistribution,
  oneHotCategorical,
  poisson,
  type Support,
} from '../../../dists/index.ts'
import { foldIn, type Key, key as makeKey } from '../../../random/index.ts'
import {
  add,
  argmax,
  cast,
  floor,
  full,
  greater,
  primalOf,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import { isolated } from '../../_stack.ts'
import { handle, isDiscrete, isFiniteDiscrete, seed, traceOf } from '../../handlers.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import { type Model, type PlateFrame, param, sample } from '../../primitives.ts'
import {
  type AutoGuide,
  type AutoGuideOptions,
  cachedGuideSites,
  type GuideSite,
  meanFieldMarginal,
  meanFieldSite,
  withPlates,
} from './guides.ts'

/** How a discrete site is guided: by what family of distribution over its values. */
export type DiscreteFamily = 'bernoulli' | 'categorical' | 'oneHot' | 'counts'

/** One discrete latent site a guide covers, at full plate size. */
export interface DiscreteGuideSite {
  readonly name: string
  /** `bernoulli` (a 0/1 value), `categorical` (an integer in `low` to `low + states - 1`), `oneHot` (a one-hot vector) or `counts` (an integer from `low`, unbounded). */
  readonly family: DiscreteFamily
  /** The shape of the value at full plate size (a one-hot site's last axis is its states). */
  readonly shape: readonly number[]
  /** The batch shape of the guide's distribution at full plate size: the value's shape without a one-hot site's state axis. */
  readonly batchShape: readonly number[]
  /** The smallest value. */
  readonly low: number
  /** The number of states (Infinity for `counts`). */
  readonly states: number
  /** The site's plates, outermost first. */
  readonly plates: readonly PlateFrame[]
  /** Whether any of its plates is subsampled. */
  readonly subsampled: boolean
}

const product = (shape: readonly number[]): number => shape.reduce((a, b) => a * b, 1)

/**
 * The family of guide a discrete support gets, or the reason it has none: a Bernoulli for a boolean, a categorical for a
 * finite integer range, a one-hot categorical for a one-hot vector, a Poisson for the integers from some value upwards.
 *
 * @param support - The support of a discrete site.
 * @returns The family with the lowest value and the number of states, or a sentence saying why there is none.
 * @concept variational-inference
 * @example
 * ```ts
 * import { guideFamilyOf } from 'omai-engine/probprog'
 * guideFamilyOf({ kind: 'integerInterval', low: 0, high: Infinity }) // => { family: 'counts', low: 0, states: Infinity }
 * ```
 */
export function guideFamilyOf(
  support: Support,
): { readonly family: DiscreteFamily; readonly low: number; readonly states: number } | string {
  switch (support.kind) {
    case 'boolean':
      return { family: 'bernoulli', low: 0, states: 2 }
    case 'oneHot':
      return { family: 'oneHot', low: 0, states: Number.NaN }
    case 'integerInterval':
      if (!Number.isFinite(support.low)) return 'an integer site unbounded below has no guide family'
      return Number.isFinite(support.high)
        ? { family: 'categorical', low: support.low, states: support.high - support.low + 1 }
        : { family: 'counts', low: support.low, states: Number.POSITIVE_INFINITY }
    case 'counts':
      return 'a multinomial count vector has no guide family'
    default:
      return `the support ${support.kind} is not discrete`
  }
}

/**
 * The discrete latent sites of a model as the discrete guide sees them (plates at full size, in execution order): the sites
 * on a Bernoulli, categorical, one-hot, finite integer or count support, with the family their guide has.
 *
 * @param model - The model.
 * @param data - Its data.
 * @returns The sites.
 * @throws OmaiError with code `value` for a discrete latent site with a support no guide family covers (a multinomial count
 *   vector, an integer unbounded below).
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteGuideSites, plate, sample } from 'omai-engine/probprog'
 * import { categorical } from 'omai-engine/dists'
 * const sites = discreteGuideSites(() => plate('n', 4, () => sample('z', categorical({ probs: [0.2, 0.3, 0.5] }))), undefined)
 * [sites[0]?.family, sites[0]?.states, sites[0]?.shape] // => ['categorical', 3, [4]]
 * ```
 */
export function discreteGuideSites<D = void>(model: Model<D>, data: D): DiscreteGuideSite[] {
  const proto = isolated(() => traceOf(seed(model, makeKey(0)), data))
  const out: DiscreteGuideSite[] = []
  for (const site of proto.sites.values()) {
    if (site.type !== 'sample' || site.isObserved || site.isFactor || !isDiscrete(site.fn.support)) continue
    const f = guideFamilyOf(site.fn.support)
    if (typeof f === 'string')
      throw new OmaiError('value', `guide: discrete site ${site.name}: ${f}`, { site: site.name })
    const shape = [...site.value.shape]
    for (const frame of site.plates) {
      const axis = shape.length - site.fn.eventShape.length + frame.dim
      if (axis >= 0 && frame.subsampleSize !== frame.size) shape[axis] = frame.size
    }
    const onehot = f.family === 'oneHot'
    out.push({
      name: site.name,
      family: f.family,
      shape,
      batchShape: onehot ? shape.slice(0, -1) : shape,
      low: f.low,
      states: onehot ? (shape[shape.length - 1] ?? 0) : f.states,
      plates: site.plates.filter((p) => p.dim < 0).reverse(),
      subsampled: site.plates.some((p) => p.subsampleSize !== p.size),
    })
  }
  return out
}

/** A distribution on the integers shifted up by `low`: its values are the base's plus `low`. */
function shifted(base: Distribution, low: number): Distribution {
  if (low === 0) return base
  const high = base.support.kind === 'integerInterval' ? base.support.high + low : Number.POSITIVE_INFINITY
  return defineDistribution({
    name: `shifted(${base.name})`,
    params: base.params,
    support: { kind: 'integerInterval', low, high },
    batchShape: base.batchShape,
    logProb: (x) => base.logProb(sub(x, low)),
    sample: (key, shape) => add(base.sample(key, shape), low),
    mean: () => add(base.mean(), low),
    variance: () => base.variance(),
    mode: () => add(base.mode(), low),
    entropy: () => base.entropy(),
  })
}

/**
 * The name of the parameter of a discrete site's guide: its logits, or the rate of a count site.
 *
 * @param site - The discrete guide site.
 * @returns `<site>_auto_logits`, or `<site>_auto_rate` for a count site.
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteGuideSites, discreteParamName, sample } from 'omai-engine/probprog'
 * import { bernoulli, poisson } from 'omai-engine/dists'
 * const sites = discreteGuideSites(() => { sample('c', bernoulli({ probs: 0.3 })); sample('k', poisson(2)) }, undefined)
 * sites.map(discreteParamName) // => ['c_auto_logits', 'k_auto_rate']
 * ```
 */
export const discreteParamName = (site: DiscreteGuideSite): string =>
  `${site.name}${site.family === 'counts' ? '_auto_rate' : '_auto_logits'}`

/**
 * The distribution of one discrete site at given parameters: a Bernoulli of the logits, a categorical (shifted to the site's
 * lowest value), a one-hot categorical, or a Poisson (shifted).
 *
 * @param site - The discrete guide site.
 * @param parameter - The logits (`[...batch, states]`, or `[...batch]` for a Bernoulli) or the rate of a count site.
 * @returns The distribution.
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteMarginal, discreteGuideSites, sample } from 'omai-engine/probprog'
 * import { bernoulli } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * const site = discreteGuideSites(() => { sample('c', bernoulli({ probs: 0.3 })) }, undefined)[0]
 * site === undefined ? 0 : item(discreteMarginal(site, 0).mean()) // => 0.5
 * ```
 */
export function discreteMarginal(site: DiscreteGuideSite, parameter: TensorLike): Distribution {
  switch (site.family) {
    case 'bernoulli':
      return bernoulli({ logits: parameter })
    case 'oneHot':
      return oneHotCategorical({ logits: parameter })
    case 'categorical':
      return shifted(categorical({ logits: parameter }), site.low)
    case 'counts':
      return shifted(poisson(parameter), site.low)
  }
}

/** One discrete site of the guide program: its parameter learned per element of the site's plates, the draw inside them. */
function discreteSite(site: DiscreteGuideSite): void {
  withPlates(site.plates, () => {
    if (site.family === 'counts') {
      const rate = param(discreteParamName(site), full(site.batchShape, 1), { support: { kind: 'positive' } })
      sample(site.name, discreteMarginal(site, rate))
      return
    }
    const states = site.family === 'bernoulli' ? [] : [site.states]
    const logits = param(discreteParamName(site), zeros([...site.batchShape, ...states]), {
      eventDim: states.length,
    })
    sample(site.name, discreteMarginal(site, logits))
  })
}

const paramOf = (params: Readonly<Record<string, TensorLike>>, name: string): Value => {
  const v = params[name]
  if (v === undefined) throw new OmaiError('value', `guide: no parameter ${name}`)
  return primalOf(v as Value)
}

/**
 * Hide the unbounded discrete sites from `guideSites`, which refuses them: marking a site as summed out is what makes it skip
 * the site, and the discrete guide draws those sites itself.
 */
function withoutUnboundedDiscrete<D>(model: Model<D>): Model<D> {
  return handle(model, () => ({
    process: (msg) => {
      if (msg.type !== 'sample' || msg.isObserved || msg.isFactor || msg.fn === undefined) return
      if (isDiscrete(msg.fn.support) && !isFiniteDiscrete(msg.fn.support) && msg.infer.enumerate === undefined)
        msg.infer = { ...msg.infer, enumerate: 'parallel' }
    },
  }))
}

/** The discrete sites of a model, found once per data value. */
function cachedDiscreteSites<D>(model: Model<D>): (data: D) => DiscreteGuideSite[] {
  let last: { readonly data: D; readonly sites: DiscreteGuideSite[] } | undefined
  return (data) => {
    if (last !== undefined && last.data === data) return last.sites
    const sites = discreteGuideSites(model, data)
    last = { data, sites }
    return sites
  }
}

/**
 * The mean-field guide for a model with discrete latent sites: a normal on the unconstrained scale for each continuous site
 * (`<site>_auto_loc`, `<site>_auto_scale`, as {@link autoNormal}) and, for each discrete site, a distribution with learned
 * parameters per element: logits (`<site>_auto_logits`, `[...plates, states]`, or `[...plates]` for a Bernoulli site) for a
 * Bernoulli, categorical or one-hot site, a rate (`<site>_auto_rate`) for a site on the non-negative integers. The logits start
 * at zero (uniform) and the rate at one. The guide covers every discrete latent the model has, including those a
 * model-side enumeration would sum out and those on an unbounded support; the sites are scored and sampled inside the plates
 * of the model's, so the logits of a subsampled plate are subsampled.
 *
 * Its discrete draws have no reparameterised sampler, so the estimator decides how the gradient of their parameters is
 * formed: score-function terms with baselines (`traceGraphElbo`, `traceElbo`), the sum over the cells (`traceEnumElbo`, exact
 * while the cells fit), the multi-sample bound with leave-one-out baselines (`vimcoElbo`), or a relaxation of the site
 * (`relaxedElbo`, `straightThroughElbo`). The posterior reads the fitted guide: the marginal of a discrete site is its
 * categorical, Bernoulli or Poisson, the draws are independent across sites.
 *
 * @param model - The model.
 * @param options - Initialisation and initial scale of the continuous sites.
 * @returns The guide.
 * @throws OmaiError with code `value` (when the guide is built for data) for a discrete site on a support no family covers.
 * @concept variational-inference
 * @index function Mean-field guide with learned logits per discrete site and normals for the rest.
 * @example
 * ```ts
 * import { autoDiscrete, plate, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { categorical } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => { plate('n', 4, () => { sample('z', categorical({ probs: [0.2, 0.3, 0.5] })) }) }
 * const t = traceOf(seed(autoDiscrete(model), key(0)), undefined)
 * [...t.sites.keys()].filter((s) => s.startsWith('z')) // => ['z_auto_logits', 'z']
 * ```
 */
export function autoDiscrete<D = void>(model: Model<D>, options: AutoGuideOptions = {}): AutoGuide<D> {
  const continuousOf = cachedGuideSites(withoutUnboundedDiscrete(model))
  const discreteOf = cachedDiscreteSites(model)
  const initScale = options.initScale ?? 0.1
  const program = (data: D): unknown => {
    for (const s of continuousOf(data)) meanFieldSite(s, { ...options, initScale })
    for (const s of discreteOf(data)) discreteSite(s)
    return undefined
  }
  const marginals = (params: Readonly<Record<string, TensorLike>>, data: D): Record<string, Distribution> => {
    const out: Record<string, Distribution> = {}
    for (const s of continuousOf(data)) out[s.name] = meanFieldMarginal(s, params)
    for (const s of discreteOf(data)) out[s.name] = discreteMarginal(s, paramOf(params, discreteParamName(s)))
    return out
  }
  const median = (params: Readonly<Record<string, TensorLike>>, data: D): Record<string, Value> => {
    const out: Record<string, Value> = {}
    for (const s of continuousOf(data))
      out[s.name] = primalOf(s.bijector.forward(paramOf(params, `${s.name}_auto_loc`)))
    for (const s of discreteOf(data)) {
      const p = paramOf(params, discreteParamName(s))
      out[s.name] =
        s.family === 'bernoulli'
          ? cast(greater(p, 0), 'float64')
          : s.family === 'counts'
            ? add(floor(p), s.low)
            : add(cast(argmax(p, -1), 'float64'), s.low)
    }
    return out
  }
  return Object.assign(program, {
    kind: 'autoDiscrete',
    paramsKind: 'discrete' as const,
    model,
    sites: (data: D): readonly GuideSite[] => continuousOf(data),
    median,
    posterior: (params: Readonly<Record<string, TensorLike>>, data: D): Posterior => {
      const ms = marginals(params, data)
      const names = Object.keys(ms)
      return definePosterior({
        form: 'variational',
        engine: 'svi',
        sites: names,
        marginals: ms,
        sampler: (key: Key, n: number) => {
          const out: Record<string, Tensor> = {}
          names.forEach((name, i) => {
            out[name] = primalOf((ms[name] as Distribution).sample(foldIn(key, i), [n]))
          })
          return out
        },
        logProb: (values) =>
          names.reduce((acc, name) => {
            const v = values[name]
            if (v === undefined) throw new OmaiError('value', `guide posterior: no value for ${name}`)
            return acc + toFlat(sum((ms[name] as Distribution).logProb(v))).reduce((x, y) => x + y, 0)
          }, 0),
      })
    },
  })
}

/**
 * The number of joint states of the discrete sites of a guide for a model: the product over the sites of their states to the
 * power of their elements.
 *
 * @param sites - The discrete guide sites.
 * @returns The cells, Infinity when a site is unbounded.
 * @concept variational-inference
 * @example
 * ```ts
 * import { discreteCells, discreteGuideSites, plate, sample } from 'omai-engine/probprog'
 * import { categorical } from 'omai-engine/dists'
 * discreteCells(discreteGuideSites(() => plate('n', 3, () => { sample('z', categorical({ probs: [0.2, 0.3, 0.5] })) }), undefined)) // => 27
 * ```
 */
export function discreteCells(sites: readonly DiscreteGuideSite[]): number {
  return sites.reduce(
    (cells, s) => cells * (s.family === 'counts' ? Number.POSITIVE_INFINITY : s.states ** product(s.batchShape)),
    1,
  )
}
