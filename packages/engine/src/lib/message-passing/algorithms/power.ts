/**
 * Power and fractional expectation propagation (Minka 2004; Wiegerinck and Heskes 2002) as an algorithm of its own: the
 * engine of `engine.ts` with a power on the factors. A factor with power p is approximated by an exponential-family
 * message whose p-th power stands in for the factor to the power p: the cavity removes only the p-th power of the
 * factor's own message, the tilted distribution is the factor to the power p times that cavity, and the new message is
 * the moment match divided by p. Power 1 is expectation propagation; a power below one makes each update a smaller
 * step, which damps the divergence of EP on difficult models and moves the fixed points toward the covering,
 * mass-seeking end of the alpha-divergence family. The powers are per factor (`powers` by factor id, `power` for the
 * rest), and apply to the factors whose operator supports one (`FactorOperator.power`: the probit and logistic links,
 * `numericOperator`, and a `gate` of closed-form branches over one variable); the others keep power 1. On a model with one Gaussian variable and Gaussian factors every power
 * gives the exact posterior, and the library's `gaussianEp` of `pgm` (Gaussian-latent models, power in (0, 1]) is the
 * reference where the two overlap.
 *
 * @index module Power and fractional EP: per-factor powers on the message-passing engine, as an algorithm and a method.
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
import type { CompiledFactor, CompiledGraph } from '../core/graph.ts'
import { takesPower } from '../core/types.ts'
import { momentProjection } from '../engine/projections.ts'
import { messagePassingAlgorithm, messagePassingChannels } from '../engine/run.ts'
import type { MpState } from '../engine/state.ts'
import type { EdgeMessage, NonConvergence } from './alpha.ts'
import {
  type EpPath,
  epContract,
  epDefaults,
  type MessagePassingOptions,
  messagePassingOptions,
  messagePassingSettings,
  messagePassingSpace,
} from './named.ts'

/** The knobs of power EP: the common ones and the powers. */
export interface PowerEpOptions extends MessagePassingOptions {
  /** The power of every factor whose operator supports one and that `powers` does not name (default 0.5). */
  readonly power?: number
  /** Powers by factor id (`f<i>` or the id the factor was given), which override `power`. */
  readonly powers?: Readonly<Record<string, number>>
}

/** The defaults of power EP: those of EP, with the power one half (fractional EP). */
export const powerEpDefaults: Required<Omit<MessagePassingOptions, 'order' | 'initial'>> & { readonly power: number } =
  {
    ...epDefaults,
    power: 0.5,
  }

/**
 * The same graph with the powers of its factors replaced: `powerOf` is asked for every factor, and a factor whose
 * operator does not support a power may only be given 1.
 *
 * @param g - The compiled graph.
 * @param powerOf - The power of a factor.
 * @returns A graph that shares everything with `g` but the powers.
 * @throws OmaiError with code `value` for a power that is not positive and finite, or one asked of an operator that has no power.
 * @concept expectation-propagation
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, gaussianPrior, withPowers } from 'omai-engine/message-passing'
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'x', family: { kind: 'gaussian' } }, { name: 'y', family: { kind: 'bernoulli' }, observed: 1 }],
 *     factors: [gaussianPrior('x', 0, 1), { operator: 'probit', args: ['y', 'x'] }],
 *   },
 *   defaultOperators(),
 * )
 * withPowers(g, (f) => (f.operator.name === 'probit' ? 0.5 : 1)).factors.map((f) => f.power) // => [1, 0.5]
 * ```
 */
export function withPowers(g: CompiledGraph, powerOf: (f: CompiledFactor) => number): CompiledGraph {
  return {
    ...g,
    factors: g.factors.map((f) => {
      const power = powerOf(f)
      if (!(power > 0 && Number.isFinite(power)))
        throw new ParameterError(`power EP: the power of ${f.id} must be positive, got ${power}`)
      if (power !== 1 && !takesPower(f.operator, f.params))
        throw new ParameterError(`power EP: ${f.id} (${f.operator.name}) does not support a power`)
      return power === f.power ? f : { ...f, power }
    }),
  }
}

/** What {@link powerEpAlgorithm} writes. */
export interface PowerEpChannels {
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
 * The channels of {@link powerEpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { powerEpChannels } from 'omai-engine/message-passing/algorithms'
 * Object.keys(powerEpChannels).length // => 14
 * ```
 */
export const powerEpChannels: ChannelTable<PowerEpChannels> = {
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
 * Power expectation propagation (Minka 2004) on a factor graph, with fractional EP (every supporting factor at one
 * power below 1) as its default. The cavity of a factor with power p is the belief divided by the p-th power of the
 * factor's message, the tilted distribution is the factor to the power p times the cavity, and the message is the
 * moment match divided by p; the evidence on the tape is the power-EP energy
 * `sum_a log Z_a / p_a + sum_v (1 - sum_a 1 / p_a) A(belief_v)`. Power 1 everywhere is `epAlgorithm`; every power is
 * exact for Gaussian factors on one Gaussian variable; a power below one steps less and damps EP's oscillation at the
 * price of fixed points that are not EP's. An improper update is repaired as in EP and counted on the tape. The state is
 * the messages, so a run serialises, resumes and has anytime snapshots as every engine run does.
 *
 * @param g - The compiled graph.
 * @param options - The powers, plus schedule, granularity, damping, improper policy, tolerance and sweep cap.
 * @returns The algorithm; its tape is described by {@link epContract}.
 * @throws OmaiError with code `value` for a power that is not positive, or one set on a factor whose operator has none.
 * @concept power-ep
 * @reference Minka, T. (2004). Power EP. Microsoft Research Technical Report MSR-TR-2004-149.
 * @reference Wiegerinck, W. and Heskes, T. (2002). Fractional belief propagation. Advances in Neural Information Processing Systems 15.
 * @index algorithm Power and fractional EP: per-factor powers on the message-passing engine.
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, gaussianPrior, marginalsOf, powerEpAlgorithm } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'x', family: { kind: 'gaussian' } }, { name: 'y', family: { kind: 'bernoulli' }, observed: 1 }],
 *     factors: [gaussianPrior('x', 0, 1), { operator: 'probit', args: ['y', 'x'] }],
 *   },
 *   defaultOperators(),
 * )
 * // One probit site at power one half: the posterior mean is 0.5639, where EP (power 1) gives 0.5642.
 * const r = runAlgorithm(powerEpAlgorithm(g, { power: 0.5 }), { maxSteps: 200 })
 * Number(marginalsOf(g, r.state).x?.mean).toFixed(4) // => '0.5639'
 * ```
 */
export function powerEpAlgorithm(
  g: CompiledGraph,
  options: PowerEpOptions = {},
): Algorithm<MpState, keyof PowerEpChannels> {
  const power = options.power ?? powerEpDefaults.power
  const named = options.powers ?? {}
  const ids = new Set(g.factors.map((f) => f.id))
  for (const id of Object.keys(named)) {
    if (!ids.has(id)) throw new ParameterError(`power EP: there is no factor with the id ${id}`)
  }
  const powered = withPowers(g, (f) => named[f.id] ?? (takesPower(f.operator, f.params) ? power : 1))
  const alg = messagePassingAlgorithm(powered, messagePassingSettings(momentProjection, epDefaults, options))
  return { ...alg, name: 'power-ep' }
}

/**
 * Power EP on a graph as a method: the common knobs and the `power` as a space, the tape as {@link epContract}, so a
 * session, a worker or a power slider drives it by configuration (per-factor powers are an option of
 * {@link powerEpAlgorithm}, not of the space).
 *
 * @param g - The compiled graph.
 * @returns The method, named `power-ep`.
 * @concept power-ep
 * @index function The power EP method of a graph: a power knob beside the EP ones, typed tape.
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, gaussianPrior, powerEpMethod } from 'omai-engine/message-passing'
 * const g = compileGraph({ variables: [{ name: 'x', family: { kind: 'gaussian' } }], factors: [gaussianPrior('x', 0, 1)] }, defaultOperators())
 * Object.keys(powerEpMethod(g).config.spaces).includes('power') // => true
 * ```
 */
export function powerEpMethod(g: CompiledGraph): Method<MpState, Config, EpPath> {
  const base = messagePassingSpace(powerEpDefaults)
  return defineMethod<MpState, Config, EpPath>({
    name: 'power-ep',
    config: dict({
      ...base.spaces,
      power: real(0.05, 1, {
        default: powerEpDefaults.power,
        description: 'the power of every factor that supports one (1 is EP, below 1 is fractional EP)',
      }),
    }),
    // Widened: the method's contract names the paths.
    make: (c): Algorithm<MpState> => {
      const power = typeof c['power'] === 'number' ? c['power'] : undefined
      return powerEpAlgorithm(g, { ...messagePassingOptions(c), ...(power === undefined ? {} : { power }) })
    },
    contract: epContract,
  })
}
