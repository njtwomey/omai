/**
 * Alpha-divergence message passing (Minka 2005): expectation propagation whose local update minimises the
 * alpha-divergence between the tilted distribution (the factor times its cavity) and the approximation, instead of the
 * Kullback-Leibler divergence KL(p || q) that moment matching minimises. One knob, `alpha`, runs the family: alpha = 1 is
 * expectation propagation (KL(p || q), which covers all of the tilted mass, even where that makes q too wide: it is
 * mass-covering and zero-avoiding), and alpha toward 0 approaches KL(q || p), the variational objective (which sits on
 * one mode of the tilted distribution and underestimates its width: mode-seeking and zero-forcing). In between, alpha
 * = 1/2 is the Hellinger distance. The update of an edge is the fixed point of "moment-match the distribution
 * proportional to f^alpha cavity^alpha q^(1 - alpha)", which is the stationarity condition of D_alpha over an
 * exponential family; the first sweep of that iteration at alpha = 1 is the EP update, so the sweep of alphas
 * interpolates between the two methods the library already has.
 *
 * @index module Alpha-divergence message passing: the alpha slot of the engine, as an algorithm and a method.
 */

import type { Json } from '../../base/index.ts'
import { dict, real } from '../../space/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type CountSteps,
  defineMethod,
  type Method,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../trace/index.ts'
import { ParameterError } from '../core/errors.ts'
import type { CompiledGraph } from '../core/graph.ts'
import { takesPower } from '../core/types.ts'
import type { Projection } from '../engine/projections.ts'
import { messagePassingAlgorithm, messagePassingChannels } from '../engine/run.ts'
import type { MpState } from '../engine/state.ts'
import {
  type EpPath,
  epContract,
  epDefaults,
  type MessagePassingOptions,
  messagePassingOptions,
  messagePassingSettings,
  messagePassingSpace,
} from './named.ts'

/** The knobs of alpha-divergence message passing: the common ones and `alpha`. */
export interface AlphaEpOptions extends MessagePassingOptions {
  /** The alpha of the divergence in (0, 1]: 1 is EP (KL(p || q)), toward 0 the variational direction (KL(q || p)). */
  readonly alpha?: number
}

/** The defaults of alpha-divergence message passing: those of EP with alpha one half (the Hellinger divergence). */
export const alphaEpDefaults: Required<Omit<MessagePassingOptions, 'order' | 'initial'>> & { readonly alpha: number } =
  {
    ...epDefaults,
    alpha: 0.5,
  }

/**
 * The projection of an alpha-divergence: the slot of the engine that, for every factor whose operator supports a power,
 * replaces the moment match by the minimiser of D_alpha(f cavity || q) in the family (alpha = 1 is the moment match).
 * Factors without a power keep their own message rule.
 *
 * @param alpha - The alpha in (0, 1].
 * @returns The projection, to be used as `EngineSettings.projection`.
 * @throws OmaiError with code `value` for an alpha outside (0, 1].
 * @concept alpha-divergence
 * @index function The alpha-divergence projection slot: alpha 1 is EP, toward 0 variational.
 * @example
 * ```ts
 * import { alphaProjection } from 'omai-engine/message-passing'
 * alphaProjection(0.5).name // => 'alpha(0.5)'
 * ```
 */
export function alphaProjection(alpha: number): Projection<'ep-energy'> {
  if (!(alpha > 0 && alpha <= 1)) throw new ParameterError(`alpha: alpha must be in (0, 1], got ${alpha}`)
  return {
    name: `alpha(${alpha})`,
    hook: 'ep',
    arguments: 'cavity',
    evidence: 'ep-energy',
    alpha,
    description: `minimise the alpha-divergence with alpha = ${alpha} of the tilted distribution (1: EP, toward 0: variational)`,
  }
}

/** One record of the `message` channel. */
export type EdgeMessage = {
  readonly factor: number
  readonly variable: string
  readonly operator: string
  readonly eta: readonly number[]
}

/** One record of the `verdict` channel. */
export type NonConvergence = { readonly status: string; readonly reason: string }

/** What {@link alphaEpAlgorithm} writes. */
export interface AlphaEpChannels {
  readonly change: RealSteps
  readonly sweeps: RealSteps
  readonly updates: CountSteps
  readonly improper: CountSteps
  readonly skipped: CountSteps
  readonly damped: CountSteps
  readonly reset: CountSteps
  readonly unresolved: CountSteps
  readonly repairs: Stepped<readonly Json[]>
  readonly restarts: RealSteps
  readonly evidence: RealSteps
  readonly message: Stepped<readonly EdgeMessage[]>
  readonly marginals: Stepped<readonly Json[]>
  readonly verdict: Stepped<readonly NonConvergence[]>
}

/**
 * The channels of {@link alphaEpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { alphaEpChannels } from 'omai-engine/message-passing/algorithms'
 * Object.keys(alphaEpChannels).length // => 14
 * ```
 */
export const alphaEpChannels: ChannelTable<AlphaEpChannels> = {
  change: stepChannels.real('the largest change of a belief over the last completed sweep', 'lower'),
  sweeps: stepChannels.real('completed sweeps'),
  updates: stepChannels.integer('messages sent so far'),
  improper: stepChannels.integer('updates that would have made a belief improper, or failed'),
  skipped: stepChannels.integer('updates dropped by the improper policy'),
  damped: stepChannels.integer('updates shortened until the belief stayed proper'),
  reset: stepChannels.integer('messages reset to flat'),
  unresolved: stepChannels.integer(
    'updates of the last completed sweep that could not be computed (those messages were not recomputed)',
  ),
  repairs: messagePassingChannels.repairs,
  restarts: stepChannels.real('automatic restarts from the start messages with a stronger damping'),
  evidence: stepChannels.real('the EP (or Bethe) estimate of the log evidence', 'higher'),
  message: stepChannel(
    'a message from a factor to a variable (ids: the factor id and the variable name)',
    valueTypes.record({
      factor: valueTypes.integer(),
      variable: valueTypes.text(),
      operator: valueTypes.text(),
      eta: valueTypes.list(valueTypes.real()),
    }),
  ),
  marginals: stepChannel('the current marginal of every variable, by variable id', valueTypes.json()),
  verdict: stepChannel(
    'why a run that has ended did not converge (stalled, degenerate, diverged, completed)',
    valueTypes.record({ status: valueTypes.text(), reason: valueTypes.text() }),
  ),
}

/**
 * Alpha-divergence message passing (Minka 2005) on a factor graph: every factor whose operator supports a power
 * (`probit`, `logistic`, `numericOperator`) is projected by the alpha-divergence minimiser rather than by moment
 * matching, with the cavity and the other arguments mixed in as `cavity^alpha q^(1 - alpha)`; the other factors (priors,
 * linear Gaussian factors, tables) keep their closed-form rules. At `alpha = 1` the run is `epAlgorithm`. Smaller alpha
 * gives narrower, mode-seeking beliefs (at alpha -> 0 the variational ones), larger alpha wider, mass-covering ones.
 * The tape is EP's, with the evidence: the fixed points of the alpha updates are those of power EP with every factor that
 * takes a power at the power alpha (Minka 2004), so the energy reported is the power EP energy at them (`evidenceOf`; at
 * alpha 1 the EP evidence, and for the clutter problem within 0.004 nats of the quadrature from alpha 1 down to 0.1); an
 * update that fails to converge in 200 fixed-point steps keeps its last iterate. The state is the
 * messages, so a run serialises, resumes and has anytime snapshots as every engine run does.
 *
 * @param g - The compiled graph; its factors must all have power 1.
 * @param options - `alpha`, plus schedule, granularity, damping, improper policy, tolerance and sweep cap.
 * @returns The algorithm; its tape is described by {@link epContract}.
 * @throws OmaiError with code `value` for an alpha outside (0, 1], a factor with a power, or a graph none of whose factors supports a power.
 * @concept alpha-divergence
 * @reference Minka, T. (2005). Divergence measures and message passing. Microsoft Research Technical Report MSR-TR-2005-173.
 * @reference Hernandez-Lobato, J. M. et al., Black-box alpha divergence minimization (ICML 2016).
 * @index algorithm Alpha-divergence message passing: one alpha knob from EP (1) toward variational (0).
 * @example
 * ```ts
 * import { alphaEpAlgorithm, compileGraph, defaultOperators, gaussianPrior, marginalsOf } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'x', family: { kind: 'gaussian' } }, { name: 'y', family: { kind: 'bernoulli' }, observed: 1 }],
 *     factors: [gaussianPrior('x', 0, 1), { operator: 'probit', args: ['y', 'x'] }],
 *   },
 *   defaultOperators(),
 * )
 * // alpha = 1 is EP (0.5642), a smaller alpha moves the mean a little.
 * const mean = (alpha: number): string => Number(marginalsOf(g, runAlgorithm(alphaEpAlgorithm(g, { alpha }), { maxSteps: 400 }).state).x?.mean).toFixed(4)
 * [mean(1), mean(0.5)] // => ['0.5642', '0.5639']
 * ```
 */
export function alphaEpAlgorithm(
  g: CompiledGraph,
  options: AlphaEpOptions = {},
): Algorithm<MpState, keyof AlphaEpChannels> {
  const alpha = options.alpha ?? alphaEpDefaults.alpha
  const projection = alphaProjection(alpha)
  for (const f of g.factors) {
    if (f.power !== 1)
      throw new ParameterError(
        `alpha: ${f.id} has a power of its own; alpha-divergence updates take factors of power 1`,
      )
  }
  if (alpha !== 1 && !g.factors.some((f) => takesPower(f.operator, f.params)))
    throw new ParameterError('alpha: no factor of the graph supports a power, so there is nothing to project by alpha')
  const alg = messagePassingAlgorithm(g, messagePassingSettings(projection, epDefaults, options))
  return { ...alg, name: 'alpha-ep' }
}

/**
 * Alpha-divergence message passing on a graph as a method: the common knobs and `alpha` as a space, the tape as
 * {@link epContract}, so a session, a worker or an alpha slider drives it by configuration.
 *
 * @param g - The compiled graph.
 * @returns The method, named `alpha-ep`.
 * @concept alpha-divergence
 * @index function The alpha-divergence method of a graph: an alpha knob beside the EP ones, typed tape.
 * @example
 * ```ts
 * import { alphaEpMethod, compileGraph, defaultOperators, gaussianPrior } from 'omai-engine/message-passing'
 * const g = compileGraph({ variables: [{ name: 'x', family: { kind: 'gaussian' } }], factors: [gaussianPrior('x', 0, 1)] }, defaultOperators())
 * alphaEpMethod(g).name // => 'alpha-ep'
 * ```
 */
export function alphaEpMethod(g: CompiledGraph): Method<MpState, Config, EpPath> {
  const base = messagePassingSpace(alphaEpDefaults)
  return defineMethod<MpState, Config, EpPath>({
    name: 'alpha-ep',
    config: dict({
      ...base.spaces,
      alpha: real(0.05, 1, {
        default: alphaEpDefaults.alpha,
        description: 'the alpha of the divergence: 1 is EP (mass-covering), toward 0 variational (mode-seeking)',
      }),
    }),
    // Widened: the method's contract names the paths.
    make: (c): Algorithm<MpState> => {
      const alpha = typeof c['alpha'] === 'number' ? c['alpha'] : undefined
      return alphaEpAlgorithm(g, { ...messagePassingOptions(c), ...(alpha === undefined ? {} : { alpha }) })
    },
    contract: epContract,
  })
}
