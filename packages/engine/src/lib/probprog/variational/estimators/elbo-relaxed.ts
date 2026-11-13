/**
 * The ELBO estimators for a guide with discrete sites that do not use the score function over the draws: the Concrete
 * relaxation (`relaxedElbo`), the straight-through estimator (`straightThroughElbo`) and the one that picks between summing the
 * discrete sites out and the score function from the size of the problem (`discreteElbo`). The relaxed ones turn a Bernoulli or
 * one-hot categorical site into a continuous draw that is differentiable in its logits (see `relaxation.ts`) and delegate the
 * rest to the plain estimator, so the pathwise gradient flows through the relaxed draw; the temperature has a schedule, because a
 * low temperature is close to the discrete model and has a noisy gradient while a high one has a smooth gradient of a different
 * model, and the usual practice is to start high and anneal.
 */

import { OmaiError } from '../../../base/index.ts'
import { foldIn } from '../../../random/index.ts'
import { primalOf, type TensorLike, type Value } from '../../../tensor/index.ts'
import { isDiscrete, isFiniteDiscrete, seed, substitute, traceOf } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'
import { type ElboEstimate, type ElboEstimator, traceElbo } from './elbo.ts'
import { traceEnumElbo } from './elbo-enum.ts'
import { type BaselineKind, traceGraphElbo } from './elbo-graph.ts'
import { familyOfSite, RELAXABLE, type Relaxation, relaxSites } from './relaxation.ts'

/** How the temperature moves from its start to its end. */
export type AnnealShape = 'linear' | 'exponential'

/** The temperature of a relaxed estimator and how it is annealed. */
export interface TemperatureSchedule {
  /** The temperature at step 0 (default 1). */
  readonly temperature?: number
  /** The temperature after `annealSteps` steps (default the start: no annealing). */
  readonly temperatureEnd?: number
  /** The steps over which it moves from the start to the end (default 1000). */
  readonly annealSteps?: number
  /** `exponential` (default, geometric: a constant ratio per step) or `linear`. */
  readonly anneal?: AnnealShape
}

/**
 * The temperature at a step: the start, moving to the end over `annealSteps` steps (linearly or geometrically) and staying
 * there after.
 *
 * @param schedule - The start, the end, the length and the shape.
 * @param step - The step (0 is the first estimate).
 * @returns The temperature.
 * @throws OmaiError with code `value` for a temperature that is not positive.
 * @concept variational-inference
 * @example
 * ```ts
 * import { annealedTemperature } from 'omai-engine/probprog'
 * [annealedTemperature({ temperature: 1, temperatureEnd: 0.1, annealSteps: 10 }, 5), annealedTemperature({ temperature: 1, temperatureEnd: 0.1, annealSteps: 10, anneal: 'linear' }, 5)] // => [0.31622776601683794, 0.55]
 * ```
 */
export function annealedTemperature(schedule: TemperatureSchedule, step: number): number {
  const start = schedule.temperature ?? 1
  const end = schedule.temperatureEnd ?? start
  const steps = schedule.annealSteps ?? 1000
  if (!(start > 0 && end > 0)) throw new OmaiError('value', 'a relaxation temperature must be positive')
  const share = Math.min(1, Math.max(0, step / steps))
  return (schedule.anneal ?? 'exponential') === 'linear'
    ? start + (end - start) * share
    : start * (end / start) ** share
}

/** Options of {@link relaxedElbo} and {@link straightThroughElbo}. */
export interface RelaxedElboOptions extends TemperatureSchedule {
  /** Particles averaged per estimate (default 1). */
  readonly numParticles?: number
  /** Decay of the baseline of the score terms of any guide site left to the score function (default 0.9). */
  readonly baselineDecay?: number
}

/** The state of the relaxed estimators: the step (which sets the temperature) and the plain estimator's state. */
export interface RelaxedState {
  readonly step: number
  readonly inner: { readonly baseline: number | undefined }
}

/** The discrete sites of a guide that a relaxation covers, found from one run of the guide (kept per guide). */
const covered = new WeakMap<object, ReadonlySet<string>>()

function relaxableSites<D>(
  who: string,
  guide: Model<D>,
  data: D,
  params: Readonly<Record<string, TensorLike>>,
  key: Parameters<typeof seed>[1],
): ReadonlySet<string> {
  const known = covered.get(guide)
  if (known !== undefined) return known
  const primal = Object.fromEntries(Object.entries(params).map(([k, v]) => [k, primalOf(v as Value)]))
  const names = new Set<string>()
  for (const s of traceOf(seed(substitute(guide, primal), key), data).sites.values()) {
    if (s.type !== 'sample' || s.isObserved || s.isFactor || !isDiscrete(s.fn.support)) continue
    const family = familyOfSite(s)
    if (!RELAXABLE.includes(family))
      throw new OmaiError(
        'value',
        `${who}: the guide site ${s.name} is a ${family}, which has no relaxation: only bernoulli and oneHotCategorical sites can be relaxed (an integer index cannot, so a model that gathers by it needs the score function, VIMCO or enumeration)`,
        { site: s.name },
      )
    names.add(s.name)
  }
  covered.set(guide, names)
  return names
}

function relaxedEstimator(name: string, mode: Relaxation, options: RelaxedElboOptions): ElboEstimator<RelaxedState> {
  const particles = options.numParticles ?? 1
  const plain = traceElbo({
    numParticles: particles,
    ...(options.baselineDecay === undefined ? {} : { baselineDecay: options.baselineDecay }),
  })
  annealedTemperature(options, 0)
  return {
    name,
    init: () => ({ step: 0, inner: plain.init() }),
    estimate: (key, model, guide, data, params, state): ElboEstimate<RelaxedState> => {
      const sites = relaxableSites(name, guide, data, params, foldIn(key, 1 << 28))
      const temperature = annealedTemperature(options, state.step)
      const relax = { sites, temperature, mode }
      const r = plain.estimate(
        key,
        mode === 'concrete' ? relaxSites(model, relax) : model,
        relaxSites(guide, relax),
        data,
        params,
        state.inner,
      )
      return {
        ...r,
        state: { step: state.step + 1, inner: r.state },
        diagnostics: { ...r.diagnostics, temperature },
      }
    },
  }
}

/**
 * The Concrete (Gumbel-softmax) relaxation of the discrete guide sites (Maddison, Mnih and Teh 2017; Jang, Gu and Poole 2017):
 * each Bernoulli or one-hot categorical site of the guide draws a point of (0, 1) or of the simplex, `softmax((logits + Gumbel) /
 * temperature)`, which is differentiable in the logits, and the model is evaluated on that point: its prior at the site is the
 * Concrete distribution of the model's own logits at the same temperature, and the rest of the model reads the value as a real
 * number or a vector of weights. The estimate is the plain pathwise ELBO of this relaxed pair, so the gradient has no
 * score-function noise, at the price of three things. (1) It is the ELBO of the relaxed model, not a bound on the evidence of the
 * original one (declared `bound: 'none'`): it approaches the discrete ELBO as the temperature goes to zero, where the gradient's
 * variance grows (the temperature is annealed from `temperature` to `temperatureEnd` over `annealSteps` steps, as the usual
 * practice). (2) It is valid only where the model uses the site through a smooth function of its value: a site declared as
 * `oneHotCategorical` and contracted (`matmul(z, means)`), a `bernoulli` used as a number. A model that uses the value as an
 * index (`take(means, z)`, an integer `categorical`) or compares it has no relaxed meaning, and the method's `check` refuses it
 * ({@link relaxationReport} says where). (3) The fitted guide is the discrete one (the draws of its posterior are hard), while
 * the number the fit reports is that of the relaxed pair.
 *
 * @param options - The temperature schedule, the particles and the baseline decay of any remaining score-function site.
 * @returns The estimator; its state is the step, and its diagnostics carry the temperature.
 * @throws OmaiError with code `value` for a temperature that is not positive, and at the first estimate for a discrete guide site
 *   that is not a Bernoulli or one-hot categorical.
 * @concept variational-inference
 * @reference C. J. Maddison, A. Mnih, Y. W. Teh, The Concrete distribution (ICLR 2017, arXiv 1611.00712); E. Jang, S. Gu,
 *   B. Poole, Categorical reparameterization with Gumbel-softmax (ICLR 2017, arXiv 1611.01144).
 * @index estimator Concrete (Gumbel-softmax) relaxation of Bernoulli and one-hot guide sites with an annealed temperature.
 * @example
 * ```ts
 * import { relaxedElbo } from 'omai-engine/probprog'
 * relaxedElbo({ temperature: 1, temperatureEnd: 0.2 }).name // => 'relaxedElbo'
 * ```
 */
export function relaxedElbo(options: RelaxedElboOptions = {}): ElboEstimator<RelaxedState> {
  return relaxedEstimator('relaxedElbo', 'concrete', options)
}

/**
 * The straight-through estimator for the discrete guide sites (Bengio, Leonard and Courville 2013, with the Gumbel-softmax
 * surrogate of Jang et al. 2017): each Bernoulli or one-hot categorical site of the guide draws a hard value, exactly 0 or 1 or
 * one-hot, from the Gumbel-max trick, and passes the gradient of the relaxed draw backwards. The model sees the hard value and
 * scores it under its own discrete distribution, so the number the fit reports is an unbiased estimate of the ELBO of the
 * discrete guide, a lower bound on the evidence; the gradient is biased (it is the derivative of the relaxed model's through
 * the hard value) and a lower temperature makes it less biased and noisier. The model must accept one-hot values (a site
 * declared as `oneHotCategorical`, a `bernoulli` used as a number): an index use has no gradient to pass and is refused.
 *
 * @param options - The temperature schedule, the particles and the baseline decay of any remaining score-function site.
 * @returns The estimator; its state is the step, and its diagnostics carry the temperature.
 * @throws OmaiError with code `value` for a temperature that is not positive, and at the first estimate for a discrete guide
 *   site that is not a Bernoulli or one-hot categorical.
 * @concept variational-inference
 * @reference Y. Bengio, N. Leonard, A. Courville, Estimating or propagating gradients through stochastic neurons for
 *   conditional computation (2013, arXiv 1308.3432).
 * @index estimator Straight-through estimator: hard Bernoulli and one-hot draws forward, the relaxed gradient backward.
 * @example
 * ```ts
 * import { straightThroughElbo } from 'omai-engine/probprog'
 * straightThroughElbo({ temperature: 0.5 }).name // => 'straightThroughElbo'
 * ```
 */
export function straightThroughElbo(options: RelaxedElboOptions = {}): ElboEstimator<RelaxedState> {
  return relaxedEstimator('straightThroughElbo', 'straightThrough', options)
}

/** Options of {@link discreteElbo}. */
export interface DiscreteElboOptions {
  /** Particles averaged per estimate (default 1; the leave-one-out baseline needs 2 or more). */
  readonly numParticles?: number
  /** The most joint states of the guide's discrete sites that are summed over; more, and the score function is used (default 256). */
  readonly maxCells?: number
  /** The control variate of the score terms when the score function is used (default `decay`). */
  readonly baseline?: BaselineKind
  /** The decay of the moving-average baseline (default 0.9). */
  readonly baselineDecay?: number
}

/** The state of {@link discreteElbo}: how the sites are handled, and the state of the estimator that does it. */
export interface DiscreteState {
  /** `enumerate` or `score`, fixed at the first estimate (null before it). */
  readonly mode: 'enumerate' | 'score' | null
  readonly inner: unknown
}

/**
 * The ELBO for a guide with discrete sites that chooses how to handle them from the size of the problem: when the joint states
 * of the guide's finite discrete sites are no more than `maxCells` they are summed over (`traceEnumElbo`: an exact gradient
 * for their parameters, no score-function noise), otherwise they are sampled and scored with the Rao-Blackwellised
 * score function and its baseline (`traceGraphElbo`). The choice is made once, at the first estimate, from the cells of that
 * draw of the guide (a site under a plate of N elements has K^N of them), and is kept for the run; the diagnostics say which
 * (`enumerated` is 1 or 0). Both are lower bounds on the evidence with the same objective, so the choice changes the variance of
 * the gradient and the cost and not the answer.
 *
 * @param options - Particles, the cell limit and the baseline of the score function.
 * @returns The estimator; its state records the choice and the chosen estimator's state.
 * @throws OmaiError with code `value` for particles below one, or the leave-one-out baseline with fewer than two.
 * @concept variational-inference
 * @index estimator ELBO for discrete guide sites: summed when they fit, else score function.
 * @example
 * ```ts
 * import { discreteElbo } from 'omai-engine/probprog'
 * discreteElbo({ maxCells: 64 }).name // => 'discreteElbo'
 * ```
 */
export function discreteElbo(options: DiscreteElboOptions = {}): ElboEstimator<DiscreteState> {
  const particles = options.numParticles ?? 1
  const maxCells = options.maxCells ?? 256
  const enumerating = traceEnumElbo({ numParticles: particles, maxCells, guide: 'all' })
  const scoring = traceGraphElbo({
    numParticles: particles,
    baseline: options.baseline ?? 'decay',
    ...(options.baselineDecay === undefined ? {} : { baselineDecay: options.baselineDecay }),
  })
  return {
    name: 'discreteElbo',
    init: () => ({ mode: null, inner: null }),
    estimate: <D>(
      key: Parameters<ElboEstimator['estimate']>[0],
      model: Model<D>,
      guide: Model<D>,
      data: D,
      params: Readonly<Record<string, TensorLike>>,
      state: DiscreteState,
    ): ElboEstimate<DiscreteState> => {
      const mode =
        state.mode ?? (cellsOf(guide, data, params, key) <= maxCells ? ('enumerate' as const) : ('score' as const))
      // The two estimators have states of their own; the state of this one holds whichever was chosen.
      const inner: ElboEstimator = (mode === 'enumerate' ? enumerating : scoring) as ElboEstimator
      const r = inner.estimate(key, model, guide, data, params, state.mode === null ? inner.init() : state.inner)
      return {
        ...r,
        state: { mode, inner: r.state },
        diagnostics: { ...r.diagnostics, enumerated: mode === 'enumerate' ? 1 : 0 },
      }
    },
  }
}

/** The joint states of the finite discrete sites of one draw of the guide (zero when it has none: nothing to sum over). */
function cellsOf<D>(
  guide: Model<D>,
  data: D,
  params: Readonly<Record<string, TensorLike>>,
  key: Parameters<typeof seed>[1],
): number {
  const primal = Object.fromEntries(Object.entries(params).map(([k, v]) => [k, primalOf(v as Value)]))
  let cells = 0
  for (const s of traceOf(seed(substitute(guide, primal), key), data).sites.values()) {
    if (s.type !== 'sample' || s.isObserved || s.isFactor || !isFiniteDiscrete(s.fn.support)) continue
    const support = s.fn.support
    const [low, high] =
      support.kind === 'boolean' ? [0, 1] : support.kind === 'integerInterval' ? [support.low, support.high] : [0, 0]
    cells = Math.max(cells, 1) * (high - low + 1) ** s.value.shape.reduce((a, b) => a * b, 1)
  }
  return cells === 0 ? Number.POSITIVE_INFINITY : cells
}
