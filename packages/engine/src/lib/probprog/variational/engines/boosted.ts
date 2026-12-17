/**
 * Boosted variational inference: a mixture of Gaussians grown one component at a time, the way gradient boosting grows an
 * ensemble (Guo, Wang, Fan, Zhou and Blei 2016, "Boosting variational inference", arXiv:1611.05559; Miller, Foti and Adams
 * 2016, "Variational boosting", arXiv:1611.06585; Locatello, Khanna, Ghosh and Ratsch 2018, "Boosting black box variational
 * inference", arXiv:1806.02185). The components found so far are held fixed, q_{t-1} = sum_k w_k q_k; the next one is fitted to
 * what they leave unexplained, which is the gradient of the objective in the space of densities, log p(x, z) - log q_{t-1}(z),
 * by stochastic variational inference on the ELBO of the grown mixture q_t = (1 - gamma) q_{t-1} + gamma s over the new
 * component's location and scale and, with the `learned` schedule, its weight gamma. The loop that fits each component is the
 * plain `svi`, with the `autoMixtureNormal` guide of t components, the components summed out exactly by `traceEnumElbo`, and an
 * optimiser that does not move the components already fitted, so an ELBO that cannot fall at a stage (the new weight can be
 * driven to zero) rises or stays with every component. The new component starts at the point of the previous mixture's
 * neighbourhood where the residual is largest.
 */

import { type Json, maxOf, OmaiError } from '../../../base/index.ts'
import { compose, normal } from '../../../dists/index.ts'
import { adam, type GradientTransformation } from '../../../optim/index.ts'
import { foldIn, type Key, uniform } from '../../../random/index.ts'
import {
  arange,
  argmax,
  concat,
  exp,
  full,
  greaterEqual,
  isfinite,
  item,
  logicalAnd,
  logSoftmax,
  mean,
  mul,
  ones,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  take,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type StepContext,
  stepChannels,
} from '../../../trace/index.ts'
import { potentialEnergy } from '../../density.ts'
import type { Model } from '../../primitives.ts'
import { guideRatios } from '../diagnostics/guide-ratios.ts'
import { boundOfRatios } from '../diagnostics/importance-bound.ts'
import { traceEnumElbo } from '../estimators/elbo-enum.ts'
import { cachedGuideSites } from '../guides/guides.ts'
import { autoMixtureNormal } from '../guides/guides-mixture.ts'
import { svi } from './svi.ts'

/** How the weight of a new component is chosen: learned with the component, or fixed by a rule. */
export type BoostStepSchedule = 'learned' | 'frankWolfe' | 'constant'

/** Options of {@link boostedAlgorithm}. */
export interface BoostedOptions {
  /** The number of components to grow (default 3). */
  readonly components?: number
  /** The steps of the loop that fits each component (default 400). */
  readonly inner?: number
  /**
   * The weight of the new component: `learned` (default: its logit is a parameter of the stage, starting at `startWeight`, and
   * the exact gradient of the enumerated mixture moves it), `frankWolfe` (the fixed step 2 / (t + 2) of the Frank-Wolfe
   * algorithm for the t-th component counted from zero) or `constant` (`weight`).
   */
  readonly stepSchedule?: BoostStepSchedule
  /** The weight of every component after the first under `constant` (default 0.5). */
  readonly weight?: number
  /** The weight a new component starts at under `learned` (default 0.25). */
  readonly startWeight?: number
  /** The particles of the ELBO of each stage (default 2). */
  readonly numParticles?: number
  /** The learning rate of Adam in each stage (default 0.05). */
  readonly learningRate?: number
  /** The scale of the first component at the start (default 0.1); later ones start at the mean scale of the mixture. */
  readonly initScale?: number
  /** The candidates among which the start of a new component is chosen by its residual (default 64). */
  readonly candidates?: number
  /** The draws of the guide that estimate the ELBO of the mixture after each component (default 400). */
  readonly elboDraws?: number
}

/** The state of {@link boostedAlgorithm}: the mixture so far, on the unconstrained scale, and its ELBO after each component. */
export interface BoostedState {
  /** The components fitted so far. */
  readonly components: number
  /** The log weights of the components `[t]` (they sum, exponentiated, to one). */
  readonly logits: Tensor | null
  /** The locations `[t, D]` and scales `[t, D]` of the components on the unconstrained scale. */
  readonly locs: Tensor | null
  readonly scales: Tensor | null
  /** The ELBO of the mixture after each component `[t]`, estimated at fresh draws of the guide. */
  readonly elbos: Tensor | null
  /** The weight the last component got. */
  readonly weight: number
  /** The ELBO of the last stage's loop (the fit's own estimate), and why the run failed (`null` while it has not). */
  readonly stageElbo: number
  readonly failure: string | null
}

/**
 * The gradient of a record with the leading rows of each named parameter set to zero, passed to `base`: with Adam a row that
 * never sees a gradient never moves, which is how the components found so far are held fixed while the loop of `svi` fits the
 * next.
 */
function holding(base: GradientTransformation, masks: Readonly<Record<string, Value>>): GradientTransformation {
  return {
    name: `${base.name}(holding)`,
    init: base.init,
    update: (grads, state, params) =>
      base.update(
        Object.fromEntries(
          Object.entries(grads as Readonly<Record<string, Value>>).map(([name, g]) => [
            name,
            masks[name] === undefined ? g : mul(g, masks[name]),
          ]),
        ),
        state,
        params,
      ),
  }
}

/** What {@link boostedAlgorithm} writes. */
export interface BoostedRunChannels {
  readonly elbo: RealSteps
  readonly weight: RealSteps
  readonly components: RealSteps
}

/**
 * The channels of {@link boostedAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { boostedRunChannels } from 'omai-engine/probprog/variational/engines'
 * Object.keys(boostedRunChannels) // => ['elbo', 'weight', 'components']
 * ```
 */
export const boostedRunChannels: ChannelTable<BoostedRunChannels> = {
  elbo: stepChannels.real('estimated ELBO of the mixture after each component', 'higher'),
  weight: stepChannels.real('the weight of the newest component'),
  components: stepChannels.real('the components so far'),
}

/**
 * Boosted variational inference as an algorithm: each step grows the mixture by one component (so a run of `components` steps
 * ends with that many) and reports the ELBO of the mixture so far. The mixture lives on the unconstrained scale of the program's
 * latent sites; `boostedParams` gives it in the form the `autoMixtureNormal` guide reads.
 *
 * @param program - The program (closed over its data).
 * @param options - Components, the loop of each, the weight schedule and the draws that estimate the ELBO.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a non-positive count, `inner` or particles, a step schedule that is not one of the
 *   three, or a weight outside (0, 1).
 * @concept variational-inference
 * @reference F. Locatello, R. Khanna, J. Ghosh and G. Ratsch, Boosting black box variational inference (NeurIPS 2018), arXiv:1806.02185.
 * @index algorithm Boosted variational inference.
 * @example
 * ```ts
 * import { boostedAlgorithm, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const r = runAlgorithm(boostedAlgorithm(() => { sample('x', normal(0, 1)) }, { components: 2, inner: 20 }), { seed: 0, maxSteps: 5 })
 * [r.steps, r.state.components] // => [2, 2]
 * ```
 */
export function boostedAlgorithm(
  program: Model,
  options: BoostedOptions = {},
): Algorithm<BoostedState, keyof BoostedRunChannels> {
  const total = options.components ?? 3
  const inner = options.inner ?? 400
  const schedule = options.stepSchedule ?? 'learned'
  const weight = options.weight ?? 0.5
  const startWeight = options.startWeight ?? 0.25
  const particles = options.numParticles ?? 2
  const rate = options.learningRate ?? 0.05
  const s0 = options.initScale ?? 0.1
  const candidates = options.candidates ?? 64
  const draws = options.elboDraws ?? 400
  for (const [name, v] of [
    ['components', total],
    ['inner', inner],
    ['numParticles', particles],
    ['candidates', candidates],
  ] as const)
    if (!(Number.isInteger(v) && v >= 1))
      throw new OmaiError('value', `boostedAlgorithm: ${name} must be a positive integer`)
  if (!['learned', 'frankWolfe', 'constant'].includes(schedule))
    throw new OmaiError(
      'value',
      `boostedAlgorithm: the step schedule '${schedule}' is not learned, frankWolfe or constant`,
    )
  for (const [name, v] of [
    ['weight', weight],
    ['startWeight', startWeight],
  ] as const)
    if (!(v > 0 && v < 1)) throw new OmaiError('value', `boostedAlgorithm: ${name} must be between 0 and 1`)
  const sizes = cachedGuideSites(program)(undefined)
  const D = sizes.reduce((a, s) => a + s.size, 0)
  if (D < 1) throw new OmaiError('value', 'boostedAlgorithm: the program has no continuous latent site')
  const density = potentialEnergy(program, undefined)
  const logit = (p: number): number => Math.log(p / (1 - p))
  /** The residual log p(u) - log q(u) of the mixture so far at candidates drawn from it with its scales widened. */
  const bestResidual = (s: BoostedState, key: Key): Tensor => {
    const logits = s.logits as Tensor
    const locs = s.locs as Tensor
    const scales = s.scales as Tensor
    const mixture = compose.mixtureSameFamily({ logits }, compose.independent(normal(locs, scales), 1))
    // Candidates from the mixture with its scales widened by 2, 6 and 20, so that a mode far from the ones found is reached.
    const points = concat(
      [2, 6, 20].map((factor, i) =>
        primalOf(
          compose
            .mixtureSameFamily({ logits }, compose.independent(normal(locs, mul(scales, factor)), 1))
            .sample(foldIn(key, i), [Math.ceil(candidates / 3)]),
        ),
      ),
      0,
    ) as Tensor
    const logP = stack(toFlat(arange(points.shape[0] ?? 0)).map((j) => primalOf(density.fn(take(points, j)))))
    // The residual log p - log q is largest far out in the tails, where q falls faster than p; among the candidates that are
    // plausible under p (within 4 + D nats of the best) the one with the largest residual is the least covered.
    const best = maxOf(toFlat(primalOf(where(isfinite(logP), logP, Number.NEGATIVE_INFINITY))))
    const plausible = logicalAnd(isfinite(logP), greaterEqual(logP, best - (4 + D)))
    if (!Number.isFinite(best))
      throw new OmaiError('value', 'boostedAlgorithm: no candidate start has a finite density')
    const residual = where(plausible, sub(logP, mixture.logProb(points)), Number.NEGATIVE_INFINITY)
    return primalOf(take(points, item(argmax(primalOf(residual))))) as Tensor
  }
  const stage = (s: BoostedState, key: Key): BoostedState => {
    const t = s.components
    const last = t === 0
    const gamma = last ? 1 : schedule === 'frankWolfe' ? 2 / (t + 2) : schedule === 'constant' ? weight : startWeight
    const fitted = last || schedule === 'learned'
    // The start of the new component: the guide's own random start for the first, the largest residual after that.
    const start = last ? uniform(foldIn(key, 1), [D], { low: -2, high: 2 }) : bestResidual(s, foldIn(key, 1))
    const startScale = last ? full([D], s0) : mean(s.scales as Tensor, 0)
    const row = (v: Value): Value => reshape(v, [1, D])
    const locs = last ? row(start) : concat([s.locs as Tensor, row(start)], 0)
    const scales = last ? row(startScale) : concat([s.scales as Tensor, row(startScale)], 0)
    const logits = last ? zeros([1]) : concat([s.logits as Tensor, tensor([logit(gamma)])], 0)
    // Components already fitted do not move: a row of zeros in the mask for each. The new row is free; the new logit is free
    // when its weight is learned, and every old logit is held, so the new one is the one weight left to move.
    const rows = last ? ones([1, 1]) : concat([zeros([t, 1]), ones([1, 1])], 0)
    const masks: Record<string, Value> = {
      auto_locs: rows,
      auto_scales: rows,
      auto_logits: last ? zeros([1]) : concat([zeros([t]), fitted ? ones([1]) : zeros([1])], 0),
    }
    const guide = autoMixtureNormal(program, { components: t + 1 })
    const r = svi(program, undefined, {
      key: foldIn(key, 2),
      guide,
      numSteps: inner,
      optimizer: holding(adam({ learningRate: rate }), masks),
      elbo: traceEnumElbo({ numParticles: particles }),
      initParams: { auto_logits: logits, auto_locs: locs, auto_scales: scales },
    })
    if (r.status === 'diverged')
      return { ...s, failure: `the fit of component ${t + 1} diverged: ${r.detail}`, stageElbo: Number.NaN }
    const newLogits = logSoftmax(r.params['auto_logits'] as Tensor, 0) as Tensor
    const params = {
      auto_logits: newLogits,
      auto_locs: r.params['auto_locs'] as Tensor,
      auto_scales: r.params['auto_scales'] as Tensor,
    }
    const bound = boundOfRatios(guideRatios(guide, program, { params, key: foldIn(key, 3), draws }).logRatios)
    const elbo = bound.elbo.value
    return {
      components: t + 1,
      logits: newLogits,
      locs: params.auto_locs,
      scales: params.auto_scales,
      elbos: s.elbos === null ? tensor([elbo]) : concat([s.elbos, tensor([elbo])], 0),
      weight: item(exp(sliceAxis(newLogits, 0, t, t + 1))),
      stageElbo: r.elbos.length === 0 ? Number.NaN : (r.elbos[r.elbos.length - 1] as number),
      failure: null,
    }
  }
  return {
    name: 'boosted',
    config: {
      components: total,
      inner,
      stepSchedule: schedule,
      weight,
      numParticles: particles,
      learningRate: rate,
    } as Json,
    schema: channels({
      metrics: {
        elbo: {
          description: boostedRunChannels.elbo.description,
          direction: 'higher',
          quantity: 'objective',
        },
        weight: { description: boostedRunChannels.weight.description },
        components: { description: boostedRunChannels.components.description },
      },
    }),
    init: () => ({
      components: 0,
      logits: null,
      locs: null,
      scales: null,
      elbos: null,
      weight: Number.NaN,
      stageElbo: Number.NaN,
      failure: null,
    }),
    step: (s: BoostedState, ctx: StepContext) => stage(s, ctx.key),
    done: (s) => (s.failure !== null ? 'diverged' : s.components >= total ? 'converged' : undefined),
    reason: (s) => s.failure ?? `all ${total} components were fitted`,
    observe: (s): ObservationOf<BoostedRunChannels> => ({
      metrics:
        s.elbos === null
          ? {}
          : { elbo: item(take(s.elbos, s.components - 1)), weight: s.weight, components: s.components },
    }),
  }
}

/**
 * The parameters of the `autoMixtureNormal` guide that the mixture of a boosted state is: `auto_logits` (log weights), `auto_locs`
 * and `auto_scales`, to read the posterior through that guide or to evaluate the mixture.
 *
 * @param state - A state of {@link boostedAlgorithm} with at least one component.
 * @returns The parameters on the constrained scale.
 * @throws OmaiError with code `value` for a state with no component.
 * @concept variational-inference
 * @example
 * ```ts
 * import { boostedParams, type BoostedState } from 'omai-engine/probprog'
 * import { tensor } from 'omai-engine/tensor'
 * const state = { components: 1, logits: tensor([0]), locs: tensor([[1]]), scales: tensor([[2]]), elbos: tensor([-1]), weight: 1, stageElbo: -1, failure: null } as BoostedState
 * Object.keys(boostedParams(state)) // => ['auto_logits', 'auto_locs', 'auto_scales']
 * ```
 */
export function boostedParams(
  state: BoostedState,
): Readonly<Record<'auto_logits' | 'auto_locs' | 'auto_scales', Tensor>> {
  if (state.logits === null || state.locs === null || state.scales === null)
    throw new OmaiError('value', 'boostedParams: the state has no component yet')
  return { auto_logits: state.logits, auto_locs: state.locs, auto_scales: state.scales }
}
