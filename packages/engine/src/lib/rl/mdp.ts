/**
 * Tabular Markov decision processes and their exact solutions: MDPs in arrays, built directly or from an environment's
 * model, one-step Bellman backups and greedy policies, value iteration and policy iteration as traced algorithms, exact
 * policy evaluation by a linear solve, discounted occupancy measures, and discrete environments built from a transition
 * table as gymnasium's toy-text ones are.
 */

import { argmaxOf, type Json, maxOf, OmaiError, toRows } from '../base/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { uniform } from '../random/index.ts'
import type { Scene } from '../scene/index.ts'
import { dict, discrete, type OptionTable, optionTable } from '../space/index.ts'
import { fromStorage, full, type TensorLike, toFlat, toMatrix, zeros } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  scalar,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  tensor,
  toleranceStop,
  withContract,
} from '../trace/index.ts'
import type { Env, EnvModel, Outcome } from './env.ts'

/**
 * A finite Markov decision process in arrays: `transitions[(s * nActions + a) * nStates + s']` is the probability of
 * moving to `s'` and continuing, `terminal[s * nActions + a]` the probability that the action ends the episode, and
 * `rewards[s * nActions + a]` the expected immediate reward. Terminal outcomes contribute their reward but no future
 * value, which matches gymnasium's `P[s][a]` tables (`terminated` flags on outcomes) exactly.
 *
 * @concept markov-decision-processes
 */
export interface TabularMdp {
  readonly nStates: number
  readonly nActions: number
  readonly transitions: Float64Array
  readonly terminal: Float64Array
  readonly rewards: Float64Array
  readonly initial: Float64Array
  readonly gamma: number
}

/** A policy over a tabular MDP: one action per state, or action probabilities `[nStates][nActions]`. */
export type TabularPolicy = readonly number[] | readonly (readonly number[])[]

/**
 * Build a tabular MDP from nested arrays.
 *
 * @param spec - `transitions[s][a][s']` probabilities, `rewards[s][a]` expected rewards (or `rewards[s][a][s']`),
 *   optional absorbing `terminalStates`, an initial distribution (default uniform) and the discount (default 1).
 * @returns The MDP.
 * @throws OmaiError with code `value` when a row of probabilities does not sum to one, for no states or no actions, a
 *   discount outside `[0, 1]`, or an initial distribution that is not one probability per state summing to one.
 * @concept markov-decision-processes
 * @index structure A tabular MDP from transitions and rewards.
 * @example
 * ```ts
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.9 })
 * mdp.nStates // => 2
 * ```
 */
export function tabularMdp(spec: {
  readonly transitions: readonly (readonly (readonly number[])[])[]
  readonly rewards: readonly (readonly (number | readonly number[])[])[]
  readonly terminalStates?: readonly number[]
  readonly initial?: readonly number[]
  readonly gamma?: number
}): TabularMdp {
  const nS = spec.transitions.length
  const nA = spec.transitions[0]?.length ?? 0
  if (nS === 0 || nA === 0) throw new OmaiError('value', 'tabularMdp: needs at least one state and one action')
  const gamma = checkedGamma('tabularMdp', spec.gamma ?? 1)
  if (spec.initial !== undefined) {
    const total = spec.initial.reduce((a, b) => a + b, 0)
    if (spec.initial.length !== nS || spec.initial.some((p) => !(p >= 0)) || Math.abs(total - 1) > 1e-9)
      throw new OmaiError('value', `tabularMdp: the initial distribution is not ${nS} probabilities that sum to one`)
  }
  const P = new Float64Array(nS * nA * nS)
  const T = new Float64Array(nS * nA)
  const R = new Float64Array(nS * nA)
  const absorbing = new Set(spec.terminalStates ?? [])
  for (let s = 0; s < nS; s++) {
    for (let a = 0; a < nA; a++) {
      const row = spec.transitions[s]?.[a] ?? []
      let total = 0
      for (let s2 = 0; s2 < nS; s2++) total += row[s2] ?? 0
      if (Math.abs(total - 1) > 1e-9) {
        throw new OmaiError('value', `tabularMdp: transitions[${s}][${a}] sums to ${total}, not 1`)
      }
      const r = spec.rewards[s]?.[a] ?? 0
      let er = 0
      for (let s2 = 0; s2 < nS; s2++) {
        const p = row[s2] ?? 0
        er += p * (typeof r === 'number' ? r : (r[s2] ?? 0))
        if (absorbing.has(s2) || absorbing.has(s)) T[s * nA + a] = (T[s * nA + a] ?? 0) + p
        else P[(s * nA + a) * nS + s2] = p
      }
      R[s * nA + a] = absorbing.has(s) ? 0 : er
    }
  }
  const initial = Float64Array.from(spec.initial ?? toFlat(full([nS], 1 / nS)))
  return { nStates: nS, nActions: nA, transitions: P, terminal: T, rewards: R, initial, gamma }
}

/** A discount in `[0, 1]`, or an error that names the caller. */
function checkedGamma(name: string, gamma: number): number {
  if (!(gamma >= 0 && gamma <= 1))
    throw new OmaiError('value', `${name}: the discount must lie in [0, 1], got ${gamma}`)
  return gamma
}

/**
 * The tabular MDP of an environment model (gymnasium's `P` table), with every outcome's reward and `terminated` flag.
 *
 * @param model - The model (states, actions, initial distribution, outcomes).
 * @param gamma - The discount (default 1).
 * @returns The MDP.
 * @concept markov-decision-processes
 * @example
 * ```ts
 * import { mdpFromModel } from 'omai-engine/rl'
 * import { frozenLake } from 'omai-engine/environments'
 * const model = frozenLake.create().model
 * model === undefined ? 0 : mdpFromModel(model, 0.99).nStates // => 16
 * ```
 */
export function mdpFromModel<S, A>(model: EnvModel<S, A>, gamma = 1): TabularMdp {
  const nS = model.states.length
  const nA = model.actions.length
  if (nS === 0 || nA === 0) throw new OmaiError('value', 'mdpFromModel: needs at least one state and one action')
  const P = new Float64Array(nS * nA * nS)
  const T = new Float64Array(nS * nA)
  const R = new Float64Array(nS * nA)
  for (const [si, s] of model.states.entries()) {
    for (const [ai, a] of model.actions.entries()) {
      for (const o of model.transitions(s, a)) {
        const j = si * nA + ai
        R[j] = (R[j] ?? 0) + o.probability * o.reward
        if (o.terminated) T[j] = (T[j] ?? 0) + o.probability
        else {
          const k = j * nS + model.stateIndex(o.state)
          P[k] = (P[k] ?? 0) + o.probability
        }
      }
    }
  }
  const initial = new Float64Array(nS)
  for (const { probability, state } of model.initial) {
    const i = model.stateIndex(state)
    initial[i] = (initial[i] ?? 0) + probability
  }
  return {
    nStates: nS,
    nActions: nA,
    transitions: P,
    terminal: T,
    rewards: R,
    initial,
    gamma: checkedGamma('mdpFromModel', gamma),
  }
}

/**
 * The tabular MDP of an environment that exposes a model.
 *
 * @param env - The environment.
 * @param gamma - The discount (default 1).
 * @returns The MDP.
 * @throws OmaiError with code `value` when the environment has no model.
 * @concept markov-decision-processes
 * @example
 * ```ts
 * import { mdpFromEnv } from 'omai-engine/rl'
 * import { cliffWalking } from 'omai-engine/environments'
 * mdpFromEnv(cliffWalking.create()).nActions // => 4
 * ```
 */
export function mdpFromEnv<S, O, A>(env: Env<S, O, A>, gamma = 1): TabularMdp {
  if (env.model === undefined) throw new OmaiError('value', `mdpFromEnv: ${env.spec.id} has no model`)
  return mdpFromModel(env.model, gamma)
}

/**
 * Refuse a policy the MDP cannot follow: one entry per state, each an integer action in `[0, nActions)` or a row of
 * `nActions` probabilities that are not negative and sum to one. The one check of every solver that takes a policy.
 */
function checkPolicy(name: string, mdp: TabularMdp, policy: TabularPolicy): void {
  const { nStates: nS, nActions: nA } = mdp
  if (policy.length !== nS)
    throw new OmaiError('shape', `${name}: the policy has ${policy.length} entries for ${nS} states`)
  for (const [s, p] of policy.entries()) {
    if (typeof p === 'number') {
      if (!(Number.isInteger(p) && p >= 0 && p < nA))
        throw new OmaiError('value', `${name}: the action ${p} of state ${s} is not one of the ${nA} actions`)
      continue
    }
    let total = 0
    for (const q of p) total += q
    if (p.length !== nA || p.some((q) => !(q >= 0)) || Math.abs(total - 1) > 1e-9)
      throw new OmaiError('value', `${name}: the action probabilities of state ${s} are not ${nA} that sum to one`)
  }
}

function probabilities(mdp: TabularMdp, policy: TabularPolicy): Float64Array {
  checkPolicy('policy', mdp, policy)
  const { nStates: nS, nActions: nA } = mdp
  const pi = new Float64Array(nS * nA)
  for (let s = 0; s < nS; s++) {
    const p = policy[s]
    if (typeof p === 'number') pi[s * nA + p] = 1
    else for (let a = 0; a < nA; a++) pi[s * nA + a] = p?.[a] ?? 0
  }
  return pi
}

function backup(mdp: TabularMdp, V: ArrayLike<number>, gamma: number): Float64Array {
  const { nStates: nS, nActions: nA, transitions: P, rewards: R } = mdp
  const Q = new Float64Array(nS * nA)
  for (let j = 0; j < nS * nA; j++) {
    let q = R[j] ?? 0
    let future = 0
    const base = j * nS
    for (let s2 = 0; s2 < nS; s2++) future += (P[base + s2] ?? 0) * (V[s2] ?? 0)
    q += gamma * future
    Q[j] = q
  }
  return Q
}

/**
 * Action values from state values by one Bellman backup: `Q(s, a) = R(s, a) + gamma sum_s' P(s' | s, a) V(s')`.
 *
 * @param mdp - The MDP.
 * @param V - State values.
 * @param gamma - The discount (default the MDP's).
 * @returns `Q[s][a]`.
 * @concept markov-decision-processes
 * @example
 * ```ts
 * import { qFromV, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1] })
 * qFromV(mdp, [0, 0]) // => [[0, 1], [0, 0]]
 * ```
 */
export function qFromV(mdp: TabularMdp, V: readonly number[], gamma: number = mdp.gamma): number[][] {
  return toRows(backup(mdp, V, gamma), mdp.nStates, mdp.nActions)
}

/**
 * The greedy policy of action values: the first maximising action in every state.
 *
 * @param Q - `Q[s][a]`.
 * @returns One action per state.
 * @concept markov-decision-processes
 * @example
 * ```ts
 * import { greedyPolicy } from 'omai-engine/rl'
 * greedyPolicy([[0, 2, 1], [3, 3, 0]]) // => [1, 0]
 * ```
 */
export function greedyPolicy(Q: TensorLike): number[] {
  const QRows = toMatrix(Q, 'greedyPolicy')
  return QRows.map((q) => argmaxOf(q))
}

/** Options of the iterative MDP solvers. */
export interface MdpSolveOptions {
  /**
   * Stop when the largest value change of a sweep falls below this (default 1e-12). For value iteration this bounds the
   * change, not the error: the values are then within `tol gamma / (1 - gamma)` of the optimum (Puterman 1994, 6.3), so
   * at `gamma = 0.99` a tolerance of 1e-12 leaves up to 1e-10.
   */
  readonly tol?: number
  /** Iteration cap (default 10000). */
  readonly maxIterations?: number
  /** The discount (default the MDP's). */
  readonly gamma?: number
}

/** The state of {@link valueIterationAlgorithm}. */
export interface ValueIterationState {
  readonly V: Float64Array
  readonly delta: number
  readonly iteration: number
}

/** What {@link valueIterationAlgorithm} writes. */
export interface ValueIterationChannels {
  readonly delta: RealSteps
  readonly startValue: RealSteps
  readonly V: TensorSteps<'float64'>
}

/**
 * The channels of {@link valueIterationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { valueIterationChannels } from 'omai-engine/rl'
 * Object.keys(valueIterationChannels) // => ['delta', 'startValue', 'V']
 * ```
 */
export const valueIterationChannels: ChannelTable<ValueIterationChannels> = {
  delta: stepChannels.real('largest change in the state values', 'lower'),
  startValue: stepChannels.real('expected value of the initial state distribution', 'higher'),
  V: stepChannels.float64('state values', 'states'),
}

/**
 * Value iteration as an {@link Algorithm}: each step applies the Bellman optimality operator
 * `V(s) <- max_a Q(s, a)` and records the largest change (the sup-norm residual) and the value of the start states.
 *
 * @param mdp - The MDP.
 * @param options - Tolerance and discount.
 * @returns The algorithm.
 * @concept value-iteration
 * @index algorithm Value iteration, one sweep per step.
 * @example
 * ```ts
 * import { tabularMdp, valueIterationAlgorithm } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1] })
 * valueIterationAlgorithm(mdp).name // => 'valueIteration'
 * ```
 */
export function valueIterationAlgorithm(
  mdp: TabularMdp,
  options: MdpSolveOptions = {},
): Algorithm<ValueIterationState, keyof ValueIterationChannels> {
  const tol = options.tol ?? 1e-12
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const { nStates: nS, nActions: nA } = mdp
  return {
    name: 'valueIteration',
    config: { nStates: nS, nActions: nA, gamma, tol } as Json,
    schema: channels({
      metrics: {
        delta: { description: valueIterationChannels.delta.description, direction: 'lower', quantity: 'change' },
        startValue: { description: valueIterationChannels.startValue.description, direction: 'higher' },
      },
      tensors: { V: { role: 'state', description: valueIterationChannels.V.description, shape: [nS] } },
    }),
    init: () => ({ V: new Float64Array(nS), delta: Infinity, iteration: 0 }),
    step: (s) => {
      const Q = backup(mdp, s.V, gamma)
      const V = new Float64Array(nS)
      let delta = 0
      for (let i = 0; i < nS; i++) {
        V[i] = maxOf(Q.subarray(i * nA, (i + 1) * nA))
        delta = Math.max(delta, Math.abs((V[i] ?? 0) - (s.V[i] ?? 0)))
      }
      return { V, delta, iteration: s.iteration + 1 }
    },
    // The start state has made no sweep, so its infinite change says nothing.
    done: (s) =>
      s.iteration === 0 ? undefined : (divergedIfNotFinite(s.delta) ?? (s.delta < tol ? 'converged' : undefined)),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the largest change of a state value fell below the tolerance', s.delta, tol)
        : undefined,
    observe: (s): ObservationOf<ValueIterationChannels> => {
      let start = 0
      for (let i = 0; i < nS; i++) start += (mdp.initial[i] ?? 0) * (s.V[i] ?? 0)
      return {
        metrics: { ...(s.iteration === 0 ? {} : { delta: s.delta }), startValue: start },
        tensors: { V: { role: 'state', value: s.V } },
      }
    },
  }
}

/** The solution of a tabular MDP. */
export interface MdpSolution {
  readonly V: number[]
  readonly Q: number[][]
  readonly policy: number[]
  readonly iterations: number
  readonly converged: boolean
}

/**
 * Solve an MDP by value iteration (Bellman 1957): iterate the optimality operator to a fixed point, then act greedily.
 *
 * @param mdp - The MDP.
 * @param options - Tolerance, iteration cap, discount and the run options (tracer, policy).
 * @returns Optimal values, action values and a greedy policy.
 * @concept value-iteration
 * @index function Exact value iteration on a tabular MDP.
 * @example
 * ```ts
 * import { tabularMdp, valueIteration } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1] })
 * valueIteration(mdp).V // => [1, 0]
 * ```
 */
export function valueIteration(
  mdp: TabularMdp,
  options: MdpSolveOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): MdpSolution {
  const { tol, maxIterations, gamma, ...run } = options
  const solver: MdpSolveOptions = {
    ...(tol === undefined ? {} : { tol }),
    ...(gamma === undefined ? {} : { gamma }),
  }
  const result = runAlgorithm(valueIterationAlgorithm(mdp, solver), { ...run, maxSteps: maxIterations ?? 10_000 })
  const V = Array.from(result.state.V)
  const Q = qFromV(mdp, V, gamma ?? mdp.gamma)
  return { V, Q, policy: greedyPolicy(Q), iterations: result.state.iteration, converged: result.status === 'converged' }
}

/** The reward vector and transition matrix of the chain a policy induces: `V = Rpi + gamma Ppi V`. */
function policyChain(mdp: TabularMdp, policy: TabularPolicy): { Rpi: Float64Array; Ppi: Float64Array } {
  const { nStates: nS, nActions: nA, transitions: P, rewards: R } = mdp
  const pi = probabilities(mdp, policy)
  const Rpi = new Float64Array(nS)
  const Ppi = new Float64Array(nS * nS)
  for (let s = 0; s < nS; s++) {
    for (let a = 0; a < nA; a++) {
      const w = pi[s * nA + a] ?? 0
      if (w === 0) continue
      Rpi[s] = (Rpi[s] ?? 0) + w * (R[s * nA + a] ?? 0)
      const base = (s * nA + a) * nS
      for (let s2 = 0; s2 < nS; s2++) Ppi[s * nS + s2] = (Ppi[s * nS + s2] ?? 0) + w * (P[base + s2] ?? 0)
    }
  }
  return { Rpi, Ppi }
}

/** The paths policy evaluation logs, as a type. */
export type PolicyEvaluationPath = 'eval/sweep' | 'eval/delta' | 'eval/V'

/**
 * What iterative policy evaluation logs, by path: the sweep just made, the largest change in a state value in it (the
 * sup-norm residual) and the state values after it.
 */
export const policyEvaluationContract: Contract<unknown, PolicyEvaluationPath> = defineContract({
  'eval/sweep': scalar({ description: 'the Bellman sweep just made, counting from 1' }),
  'eval/delta': scalar({
    description: 'the largest change in a state value in the sweep',
    direction: 'lower',
    quantity: 'change',
  }),
  'eval/V': tensor({ role: 'state', shape: ['states'], description: 'the state values after the sweep' }),
})

/** The state of {@link policyEvaluationAlgorithm}. */
export interface PolicyEvaluationState {
  readonly V: Float64Array
  readonly delta: number
  readonly iteration: number
}

/** How a sweep updates the values: from the values of the last sweep, or in place as it goes. */
export type SweepOrder = 'synchronous' | 'in-place'

/** What a sweep order can do, for validity rules and selectors. */
export interface SweepProperties {
  /** Whether a sweep reads only the values of the previous sweep (Jacobi), not the ones it has just written. */
  readonly usesPreviousSweep: boolean
}

/**
 * The sweep orders of iterative policy evaluation as one slot: `synchronous` (every state backed up from the previous
 * sweep's values, as a matrix-vector product) and `in-place` (Gauss-Seidel: states in index order, each using the
 * newest values, which usually converges in fewer sweeps).
 *
 * @concept policy-evaluation
 * @example
 * ```ts
 * import { sweepOrders } from 'omai-engine/rl'
 * sweepOrders.where((p) => p.usesPreviousSweep) // => ['synchronous']
 * ```
 */
export const sweepOrders: OptionTable<SweepOrder, SweepProperties> = optionTable(
  {
    synchronous: {
      description: 'every state is backed up from the values of the previous sweep',
      properties: { usesPreviousSweep: true },
      space: dict({}),
      make: () => 'synchronous',
    },
    'in-place': {
      description: 'states in index order, each backed up from the newest values (Gauss-Seidel)',
      properties: { usesPreviousSweep: false },
      space: dict({}),
      make: () => 'in-place',
    },
  },
  {
    default: 'synchronous',
    label: 'sweep order',
    description: 'Whether a sweep of policy evaluation reads the old values or the ones it has just written.',
  },
)

/** What {@link policyEvaluationAlgorithm} writes. */
export interface PolicyEvaluationChannels {
  readonly 'eval/sweep': RealSteps
  readonly 'eval/delta': RealSteps
  readonly 'eval/V': TensorSteps<'float64'>
}

/**
 * The channels of {@link policyEvaluationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { policyEvaluationChannels } from 'omai-engine/rl'
 * Object.keys(policyEvaluationChannels) // => ['eval/sweep', 'eval/delta', 'eval/V']
 * ```
 */
export const policyEvaluationChannels: ChannelTable<PolicyEvaluationChannels> = {
  'eval/sweep': stepChannels.real(policyEvaluationContract['eval/sweep'].description),
  'eval/delta': stepChannels.real(policyEvaluationContract['eval/delta'].description, 'lower'),
  'eval/V': stepChannels.float64(policyEvaluationContract['eval/V'].description, 'states'),
}

/**
 * Iterative policy evaluation as an {@link Algorithm}: each step is one sweep of Bellman expectation backups
 * `V(s) <- R_pi(s) + gamma sum_s' P_pi(s, s') V(s')` over every state, from `V = 0`. It is done when the largest
 * change in a sweep falls below the tolerance.
 *
 * @param mdp - The MDP.
 * @param policy - One action per state, or action probabilities per state.
 * @param options - `tol` (default 1e-12), `gamma` (default the MDP's), the `sweep` order (default synchronous) and
 *   `init`, the values to start from (default zeros: a warm start from the values of the previous policy gives the
 *   sweeps of modified policy iteration).
 * @returns The algorithm.
 * @throws OmaiError with code `shape` when `init` does not have one value per state.
 * @concept policy-evaluation
 * @index algorithm Iterative policy evaluation.
 * @example
 * ```ts
 * import { policyEvaluationAlgorithm, tabularMdp } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.5 })
 * Array.from(runAlgorithm(policyEvaluationAlgorithm(mdp, [1, 0]), { maxSteps: 50 }).state.V) // => [1, 0]
 * ```
 */
export function policyEvaluationAlgorithm(
  mdp: TabularMdp,
  policy: TabularPolicy,
  options: MdpSolveOptions & { readonly sweep?: SweepOrder; readonly init?: ArrayLike<number> } = {},
): Algorithm<PolicyEvaluationState, PolicyEvaluationPath> {
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const tol = options.tol ?? 1e-12
  const order = sweepOrders.make({ kind: options.sweep ?? 'synchronous' })
  const nS = mdp.nStates
  const { Rpi, Ppi } = policyChain(mdp, policy)
  if (options.init !== undefined && options.init.length !== nS)
    throw new OmaiError('shape', `policyEvaluationAlgorithm: init has ${options.init.length} values for ${nS} states`)
  const start = options.init
  return {
    name: 'policyEvaluation',
    config: { nStates: nS, nActions: mdp.nActions, gamma, tol, sweep: order } as Json,
    schema: withContract(channels({}), policyEvaluationContract),
    init: () => ({
      V: start === undefined ? new Float64Array(nS) : Float64Array.from(start),
      delta: Number.POSITIVE_INFINITY,
      iteration: 0,
    }),
    step: (s, ctx) => {
      const V = order === 'in-place' ? Float64Array.from(s.V) : new Float64Array(nS)
      const read = order === 'in-place' ? V : s.V
      let delta = 0
      for (let i = 0; i < nS; i++) {
        let v = Rpi[i] ?? 0
        for (let j = 0; j < nS; j++) v += gamma * (Ppi[i * nS + j] ?? 0) * (read[j] ?? 0)
        delta = Math.max(delta, Math.abs(v - (s.V[i] ?? 0)))
        V[i] = v
      }
      const iteration = s.iteration + 1
      if (ctx.wants('eval/sweep')) ctx.log('eval/sweep', iteration)
      if (ctx.wants('eval/delta')) ctx.log('eval/delta', delta)
      if (ctx.wants('eval/V')) ctx.log('eval/V', Float64Array.from(V))
      return { V, delta, iteration }
    },
    done: (s) =>
      s.iteration === 0 ? undefined : (divergedIfNotFinite(s.delta) ?? (s.delta < tol ? 'converged' : undefined)),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the largest change of a state value fell below the tolerance', s.delta, tol)
        : undefined,
    serialise: (s) => ({
      V: Array.from(s.V),
      delta: Number.isFinite(s.delta) ? s.delta : 'Infinity',
      iteration: s.iteration,
    }),
    deserialise: (j) => {
      const o = j as { readonly V: readonly number[]; readonly delta: number | string; readonly iteration: number }
      return { V: Float64Array.from(o.V), delta: Number(o.delta), iteration: o.iteration }
    },
  }
}

/**
 * The values of a fixed policy: exactly, by solving `(I - gamma P_pi) V = R_pi` (the default), or iteratively by
 * repeated Bellman expectation backups ({@link policyEvaluationAlgorithm} run to the end).
 *
 * @param mdp - The MDP.
 * @param policy - One action per state, or action probabilities per state.
 * @param options - `method` (`'exact'` or `'iterative'`), tolerance, iteration cap, discount, the `sweep` order and,
 *   for the iterative method, the starting values `init`.
 * @returns The state values.
 * @throws OmaiError with code `value` when the exact system is singular (an improper policy with `gamma = 1`).
 * @concept policy-evaluation
 * @example
 * ```ts
 * import { policyEvaluation, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.5 })
 * policyEvaluation(mdp, [0, 0]) // => [0, 0]
 * ```
 */
export function policyEvaluation(
  mdp: TabularMdp,
  policy: TabularPolicy,
  options: MdpSolveOptions & {
    readonly method?: 'exact' | 'iterative'
    readonly sweep?: SweepOrder
    readonly init?: ArrayLike<number>
  } & TraceTarget = {},
): number[] {
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const nS = mdp.nStates
  if ((options.method ?? 'exact') === 'exact') {
    const { Rpi, Ppi } = policyChain(mdp, policy)
    const A = new Float64Array(nS * nS)
    for (let i = 0; i < nS; i++)
      for (let j = 0; j < nS; j++) A[i * nS + j] = (i === j ? 1 : 0) - gamma * (Ppi[i * nS + j] ?? 0)
    try {
      return toFlat(solve(fromStorage(A, [nS, nS], 'float64'), fromStorage(Rpi, [nS], 'float64')))
    } catch (error) {
      // The solve fails for a singular system and also for values too large for a double: its own message says which.
      const why = error instanceof Error ? error.message : String(error)
      throw new OmaiError(
        'value',
        `policyEvaluation: I - gamma P_pi could not be solved (singular when the policy never terminates): ${why}`,
      )
    }
  }
  const { tracer, policy: trace, parent } = options
  const run = runAlgorithm(policyEvaluationAlgorithm(mdp, policy, options), {
    maxSteps: options.maxIterations ?? 100_000,
    ...(tracer === undefined ? {} : { tracer }),
    ...(trace === undefined ? {} : { policy: trace }),
    ...(parent === undefined ? {} : { parent }),
  })
  return Array.from(run.state.V)
}

/** How far a policy is from the optimum, on the initial-state distribution of an environment with a model. */
export interface Suboptimality {
  /** The optimal value of the start. */
  readonly optimal: number
  /** The policy's exact value of the start. */
  readonly value: number
  /** `optimal - value`: zero for an optimal policy (up to the solver's tolerance). */
  readonly gap: number
}

/**
 * The suboptimality of a deterministic policy: its distance from the optimum of an environment that has a model: the optimal value of the
 * start (value iteration to 1e-12) less the policy's exact value (`policyEvaluation`), each averaged over the initial
 * states. The policy is asked about the observation of every model state (`env.observe`).
 *
 * @param env - An environment with a tabular model.
 * @param policy - The policy, from an observation to an action.
 * @param options - The discount (default 0.99) and the optimal state values when they are known already.
 * @returns The optimal value, the policy's value and the gap.
 * @throws OmaiError with code `value` when the environment has no model, or the policy never terminates at discount 1.
 * @concept policy-evaluation
 * @example
 * ```ts
 * import { suboptimality } from 'omai-engine/rl'
 * import { frozenLake } from 'omai-engine/environments'
 * const env = frozenLake.create({ isSlippery: false })
 * suboptimality(env, () => 0, { gamma: 0.9 }).gap > 0.5 // => true
 * ```
 */
export function suboptimality<S, O, A>(
  env: Env<S, O, A>,
  policy: (observation: O) => A,
  options: { readonly gamma?: number; readonly optimal?: readonly number[] } = {},
): Suboptimality {
  const model = env.model
  if (model === undefined) throw new OmaiError('value', `suboptimality: ${env.spec.id} has no model`)
  const gamma = options.gamma ?? 0.99
  const mdp = mdpFromModel(model, gamma)
  const optimal = options.optimal ?? valueIteration(mdp, { tol: 1e-12 }).V
  const observe = env.observe ?? ((s: S) => s as unknown as O)
  const table = model.states.map((s) => model.actionIndex(policy(observe(s))))
  const values = policyEvaluation(mdp, table)
  let start = 0
  let best = 0
  for (const { probability, state } of model.initial) {
    const i = model.stateIndex(state)
    start += probability * (values[i] ?? 0)
    best += probability * (optimal[i] ?? 0)
  }
  return { optimal: best, value: start, gap: best - start }
}

/** The state of {@link policyIterationAlgorithm}. */
export interface PolicyIterationState {
  readonly policy: readonly number[]
  readonly V: readonly number[]
  readonly changed: number
  readonly iteration: number
}

/** What {@link policyIterationAlgorithm} writes. */
export interface PolicyIterationChannels {
  readonly changed: RealSteps
  readonly startValue: RealSteps
  readonly V: TensorSteps<'float64'>
}

/**
 * The channels of {@link policyIterationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { policyIterationChannels } from 'omai-engine/rl'
 * Object.keys(policyIterationChannels) // => ['changed', 'startValue', 'V']
 * ```
 */
export const policyIterationChannels: ChannelTable<PolicyIterationChannels> = {
  changed: stepChannels.real('actions changed by the improvement step', 'lower'),
  startValue: stepChannels.real('expected value of the current policy from the start', 'higher'),
  V: stepChannels.float64('values of the current policy', 'states'),
}

/**
 * Policy iteration (Howard 1960) as an {@link Algorithm}: each step evaluates the current policy exactly and improves
 * it greedily, keeping the current action on ties so the iteration terminates; it converges when no action changes.
 *
 * @param mdp - The MDP.
 * @param options - The starting policy (default action 0 everywhere; it must terminate when `gamma = 1`) and discount.
 * @returns The algorithm.
 * @concept policy-iteration
 * @index algorithm Policy iteration on an MDP.
 * @example
 * ```ts
 * import { policyIterationAlgorithm, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.9 })
 * policyIterationAlgorithm(mdp).name // => 'policyIteration'
 * ```
 */
export function policyIterationAlgorithm(
  mdp: TabularMdp,
  options: { readonly policy?: readonly number[]; readonly gamma?: number } = {},
): Algorithm<PolicyIterationState, keyof PolicyIterationChannels> {
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const { nStates: nS, nActions: nA } = mdp
  const start = options.policy ?? toFlat(zeros([nS]))
  checkPolicy('policyIterationAlgorithm', mdp, start)
  return {
    name: 'policyIteration',
    config: { nStates: nS, nActions: nA, gamma } as Json,
    schema: channels({
      metrics: {
        changed: { description: policyIterationChannels.changed.description, direction: 'lower', quantity: 'change' },
        startValue: {
          description: policyIterationChannels.startValue.description,
          direction: 'higher',
          quantity: 'objective',
        },
      },
      tensors: { V: { role: 'state', description: policyIterationChannels.V.description, shape: [nS] } },
    }),
    init: () => ({ policy: start, V: policyEvaluation(mdp, start, { gamma }), changed: nS, iteration: 0 }),
    step: (s) => {
      const Q = backup(mdp, s.V, gamma)
      let changed = 0
      const policy = s.policy.map((current, i) => {
        const q = Q.subarray(i * nA, (i + 1) * nA)
        const best = maxOf(q)
        // Keep the current action unless another is strictly (beyond rounding) better.
        if ((q[current] ?? -Infinity) >= best - 1e-12 * Math.max(1, Math.abs(best))) return current
        changed += 1
        return argmaxOf(q)
      })
      return { policy, V: policyEvaluation(mdp, policy, { gamma }), changed, iteration: s.iteration + 1 }
    },
    done: (s) => divergedIfNotFinite(s.V) ?? (s.iteration > 0 && s.changed === 0 ? 'converged' : undefined),
    reason: (_s, _t, status) => (status === 'converged' ? 'the improvement step changed no action' : undefined),
    observe: (s): ObservationOf<PolicyIterationChannels> => {
      let v = 0
      for (let i = 0; i < nS; i++) v += (mdp.initial[i] ?? 0) * (s.V[i] ?? 0)
      return { metrics: { changed: s.changed, startValue: v }, tensors: { V: { role: 'state', value: s.V } } }
    },
  }
}

/**
 * Solve an MDP by policy iteration.
 *
 * @param mdp - The MDP.
 * @param options - Starting policy, iteration cap, discount and run options.
 * @returns Optimal values, action values and policy.
 * @concept policy-iteration
 * @example
 * ```ts
 * import { policyIteration, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.9 })
 * policyIteration(mdp).policy // => [1, 0]
 * ```
 */
export function policyIteration(
  mdp: TabularMdp,
  options: { readonly policy?: readonly number[]; readonly gamma?: number; readonly maxIterations?: number } & Partial<
    Omit<RunOptions, 'maxSteps' | 'policy'>
  > = {},
): MdpSolution {
  // `policy` is the starting policy here, so the run's trace policy is not an option (run the algorithm for that).
  const { policy, gamma, maxIterations, ...run } = options
  const alg = policyIterationAlgorithm(mdp, {
    ...(policy === undefined ? {} : { policy }),
    ...(gamma === undefined ? {} : { gamma }),
  })
  const result = runAlgorithm(alg, { ...run, maxSteps: maxIterations ?? 1000 })
  const V = [...result.state.V]
  return {
    V,
    Q: qFromV(mdp, V, gamma ?? mdp.gamma),
    policy: [...result.state.policy],
    iterations: result.state.iteration,
    converged: result.status === 'converged',
  }
}

/** Options of {@link modifiedPolicyIterationAlgorithm}. */
export interface ModifiedPolicyIterationOptions {
  /** Expectation sweeps after each greedy improvement: 1 is value iteration, large is policy iteration. */
  readonly m: number
  /** The starting policy (default action 0 everywhere; it must terminate when `gamma = 1`). */
  readonly policy?: readonly number[]
  /** The starting values (default 0), a warm start. */
  readonly init?: ArrayLike<number>
  /** The sweep size below which an unchanged policy counts as converged (default 1e-12). */
  readonly tol?: number
  /** The discount (default the MDP's). */
  readonly gamma?: number
}

/** The state of {@link modifiedPolicyIterationAlgorithm}. */
export interface ModifiedPolicyIterationState {
  readonly V: readonly number[]
  readonly policy: readonly number[]
  /** What the last step did: a greedy improvement, or one expectation sweep (the start counts as a sweep). */
  readonly phase: 'improve' | 'evaluate'
  /** Expectation sweeps since the last improvement. */
  readonly sweeps: number
  /** Actions the last improvement changed (the number of states at the start). */
  readonly changed: number
  /** The largest change of a value in the last sweep (infinite at the start). */
  readonly delta: number
  /** Steps taken. */
  readonly iteration: number
}

/** What {@link modifiedPolicyIterationAlgorithm} writes. */
export interface ModifiedPolicyIterationChannels {
  readonly changed: RealSteps
  readonly delta: RealSteps
  readonly startValue: RealSteps
  readonly V: TensorSteps<'float64'>
}

/**
 * The channels of {@link modifiedPolicyIterationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { modifiedPolicyIterationChannels } from 'omai-engine/rl'
 * Object.keys(modifiedPolicyIterationChannels) // => ['changed', 'delta', 'startValue', 'V']
 * ```
 */
export const modifiedPolicyIterationChannels: ChannelTable<ModifiedPolicyIterationChannels> = {
  changed: stepChannels.real('actions changed by the last improvement', 'lower'),
  delta: stepChannels.real('largest change of a value in the last sweep', 'lower'),
  startValue: stepChannels.real('expected value of the current values from the start', 'higher'),
  V: stepChannels.float64('the current values', 'states'),
}

/**
 * Modified policy iteration (Puterman and Shin 1978) as an {@link Algorithm}: a greedy improvement of the policy
 * (keeping the current action on ties), then `m` expectation sweeps of its values, each warm-started from the last. With
 * `m = 1` every cycle is one value-iteration backup, and as `m` grows the sweeps approach the exact evaluation of
 * policy iteration, so it spans the two. A step is an improvement or one sweep, so a trace shows both phases. It
 * converges when an improvement changes nothing and a sweep moves no value by more than `tol`.
 *
 * @param mdp - The MDP.
 * @param options - Sweeps per improvement `m`, starting policy and values, tolerance and discount.
 * @returns The algorithm.
 * @throws OmaiError with code `value` unless `m` is a positive integer, and `shape` for a starting policy or values of the wrong size.
 * @concept policy-iteration
 * @index algorithm Modified policy iteration: greedy improvement then m warm-started sweeps.
 * @example
 * ```ts
 * import { modifiedPolicyIterationAlgorithm, tabularMdp } from 'omai-engine/rl'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], gamma: 0.9 })
 * const run = runAlgorithm(modifiedPolicyIterationAlgorithm(mdp, { m: 3 }), { maxSteps: 100 })
 * [run.status, run.state.policy] // => ['converged', [1, 0]]
 * ```
 */
export function modifiedPolicyIterationAlgorithm(
  mdp: TabularMdp,
  options: ModifiedPolicyIterationOptions,
): Algorithm<ModifiedPolicyIterationState, keyof ModifiedPolicyIterationChannels> {
  const { m } = options
  if (!(Number.isInteger(m) && m >= 1))
    throw new OmaiError('value', `modifiedPolicyIterationAlgorithm: m must be a positive integer, got ${m}`)
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const tol = options.tol ?? 1e-12
  const { nStates: nS, nActions: nA } = mdp
  const start = options.policy ?? toFlat(zeros([nS]))
  const V0 = options.init === undefined ? toFlat(zeros([nS])) : Array.from(options.init)
  if (start.length !== nS || V0.length !== nS)
    throw new OmaiError('shape', `modifiedPolicyIterationAlgorithm: the policy and the values need ${nS} entries`)
  checkPolicy('modifiedPolicyIterationAlgorithm', mdp, start)
  return {
    name: 'modifiedPolicyIteration',
    config: { nStates: nS, nActions: nA, gamma, m, tol } as Json,
    schema: channels({
      metrics: {
        changed: { description: modifiedPolicyIterationChannels.changed.description, direction: 'lower' },
        delta: {
          description: modifiedPolicyIterationChannels.delta.description,
          direction: 'lower',
          quantity: 'change',
        },
        startValue: { description: modifiedPolicyIterationChannels.startValue.description, direction: 'higher' },
      },
      tensors: { V: { role: 'state', description: modifiedPolicyIterationChannels.V.description, shape: [nS] } },
    }),
    init: () => ({ V: V0, policy: start, phase: 'evaluate', sweeps: 0, changed: nS, delta: Infinity, iteration: 0 }),
    step: (s) => {
      const Q = backup(mdp, s.V, gamma)
      if (s.iteration === 0 || (s.phase === 'evaluate' && s.sweeps >= m)) {
        let changed = 0
        const policy = s.policy.map((current, i) => {
          const q = Q.subarray(i * nA, (i + 1) * nA)
          const best = maxOf(q)
          // Keep the current action unless another is strictly (beyond rounding) better.
          if ((q[current] ?? -Infinity) >= best - 1e-12 * Math.max(1, Math.abs(best))) return current
          changed += 1
          return argmaxOf(q)
        })
        return { ...s, policy, phase: 'improve', sweeps: 0, changed, iteration: s.iteration + 1 }
      }
      let delta = 0
      const V = s.V.map((v, i) => {
        const next = Q[i * nA + (s.policy[i] ?? 0)] ?? 0
        delta = Math.max(delta, Math.abs(next - v))
        return next
      })
      return { ...s, V, phase: 'evaluate', sweeps: s.sweeps + 1, delta, iteration: s.iteration + 1 }
    },
    // The first step improves, so the first sweep (and the first change) is the second step's.
    done: (s) =>
      (s.iteration < 2 ? undefined : divergedIfNotFinite(s.delta)) ??
      (s.phase === 'improve' && s.changed === 0 && s.delta < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop(
            'the improvement changed no action and the last sweep moved no value by the tolerance',
            s.delta,
            tol,
          )
        : undefined,
    observe: (s): ObservationOf<ModifiedPolicyIterationChannels> => {
      let v = 0
      for (let i = 0; i < nS; i++) v += (mdp.initial[i] ?? 0) * (s.V[i] ?? 0)
      return {
        metrics: { changed: s.changed, ...(s.iteration < 2 ? {} : { delta: s.delta }), startValue: v },
        tensors: { V: { role: 'state', value: s.V } },
      }
    },
  }
}

/**
 * The discounted occupancy measure of a policy: the expected discounted number of visits to each state,
 * `d = mu0^T (I - gamma P_pi)^{-1}`, and to each state-action pair, `d(s) pi(a | s)`. With `normalize` the measures
 * are scaled to sum to one (the discounted state distribution of policy-gradient theorems).
 *
 * @param mdp - The MDP.
 * @param policy - The policy.
 * @param options - Discount and normalisation.
 * @returns State and state-action occupancies.
 * @concept markov-decision-processes
 * @example
 * ```ts
 * import { occupancyMeasure, tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[1, 0], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 1], [0, 0]], terminalStates: [1], initial: [1, 0], gamma: 0.5 })
 * occupancyMeasure(mdp, [0, 0]).state // => [2, 0]
 * ```
 */
export function occupancyMeasure(
  mdp: TabularMdp,
  policy: TabularPolicy,
  options: { readonly gamma?: number; readonly normalize?: boolean } = {},
): { readonly state: number[]; readonly stateAction: number[][] } {
  const gamma = checkedGamma('the solver', options.gamma ?? mdp.gamma)
  const { nStates: nS, nActions: nA, transitions: P } = mdp
  const pi = probabilities(mdp, policy)
  // Solve (I - gamma P_pi)^T d = mu0.
  const A = new Float64Array(nS * nS)
  for (let s = 0; s < nS; s++) {
    for (let a = 0; a < nA; a++) {
      const w = pi[s * nA + a] ?? 0
      if (w === 0) continue
      const base = (s * nA + a) * nS
      for (let s2 = 0; s2 < nS; s2++) A[s2 * nS + s] = (A[s2 * nS + s] ?? 0) - gamma * w * (P[base + s2] ?? 0)
    }
  }
  for (let i = 0; i < nS; i++) A[i * nS + i] = (A[i * nS + i] ?? 0) + 1
  const d = toFlat(solve(fromStorage(A, [nS, nS], 'float64'), fromStorage(mdp.initial, [nS], 'float64')))
  let total = 0
  for (const x of d) total += x
  const scale = options.normalize === true && total > 0 ? 1 / total : 1
  const state = d.map((x) => x * scale)
  const stateAction = state.map((x, s) => Array.from({ length: nA }, (_, a) => x * (pi[s * nA + a] ?? 0)))
  return { state, stateAction }
}

// TODO: linear-programming solutions of MDPs (the primal LP over values and the dual LP over occupancy measures) wait
// for `linprog` in optim/linear-programming.ts (section 4.18), which is not built yet.

/** What {@link tabularEnv} needs to build an environment. */
export interface TabularEnvSpec {
  readonly id: string
  readonly description: string
  readonly nStates: number
  readonly nActions: number
  /** The outcomes of an action (gymnasium's `P[s][a]`). */
  transitions(state: number, action: number): readonly Outcome<number>[]
  /** Initial-state probabilities. */
  readonly initial: readonly number[]
  render(state: number): Scene
  /** The observation of a state (default the state itself). */
  observe?(state: number): number
  readonly maxEpisodeSteps?: number
  readonly rewardThreshold?: number
  readonly stateLabel?: string
  readonly actionLabel?: string
  /** Extra information per step (gymnasium puts the outcome probability in `info.prob`). */
  info?(state: number): Readonly<Record<string, Json>>
}

/** gymnasium's `categorical_sample`: the first index whose cumulative probability exceeds a uniform draw. */
function categoricalIndex(probs: readonly number[], u: number): number {
  let c = 0
  for (const [i, p] of probs.entries()) {
    c += p
    if (c > u) return i
  }
  return probs.length - 1
}

/**
 * A discrete environment from its transition table (gymnasium's toy-text environments): states and actions are
 * integers, `step` samples an outcome of `transitions(s, a)` (by inverse CDF, as gymnasium's `categorical_sample`),
 * and the table is exposed as the environment's `model`, so value iteration and the other planners can solve it.
 *
 * @param spec - The table, initial distribution, renderer and spec fields.
 * @returns The environment.
 * @concept environments
 * @example
 * ```ts
 * import { tabularEnv } from 'omai-engine/rl'
 * import { scene } from 'omai-engine/scene'
 * import { key } from 'omai-engine/random'
 * const coin = tabularEnv({
 *   id: 'Coin-v0', description: 'one flip', nStates: 2, nActions: 1, initial: [1, 0], render: () => scene(1, 1, []),
 *   transitions: () => [{ probability: 1, state: 1, reward: 1, terminated: true }],
 * })
 * coin.step(0, 0, key(0)).reward // => 1
 * ```
 */
export function tabularEnv(spec: TabularEnvSpec): Env<number, number, number> {
  const states = Array.from({ length: spec.nStates }, (_, i) => i)
  const actions = Array.from({ length: spec.nActions }, (_, i) => i)
  const observe = spec.observe ?? ((s: number) => s)
  const info = spec.info
  return {
    spec: {
      id: spec.id,
      description: spec.description,
      ...(spec.maxEpisodeSteps === undefined ? {} : { maxEpisodeSteps: spec.maxEpisodeSteps }),
      ...(spec.rewardThreshold === undefined ? {} : { rewardThreshold: spec.rewardThreshold }),
    },
    observationSpace: discrete(spec.nStates, spec.stateLabel === undefined ? {} : { label: spec.stateLabel }),
    actionSpace: discrete(spec.nActions, spec.actionLabel === undefined ? {} : { label: spec.actionLabel }),
    reset: (k) => {
      const s = categoricalIndex(spec.initial, uniform(k, []).data[0] ?? 0)
      return { state: s, observation: observe(s), info: { prob: 1, ...(info === undefined ? {} : info(s)) } }
    },
    step: (state, action, k) => {
      const outcomes = spec.transitions(state, action)
      const i = categoricalIndex(
        outcomes.map((o) => o.probability),
        uniform(k, []).data[0] ?? 0,
      )
      const o = outcomes[i] as Outcome<number>
      return {
        state: o.state,
        observation: observe(o.state),
        reward: o.reward,
        terminated: o.terminated,
        truncated: false,
        info: { prob: o.probability, ...(info === undefined ? {} : info(o.state)) },
      }
    },
    render: spec.render,
    observe,
    model: {
      states,
      actions,
      stateIndex: (s) => s,
      actionIndex: (a) => a,
      initial: spec.initial.flatMap((p, s) => (p > 0 ? [{ probability: p, state: s }] : [])),
      transitions: (s, a) => spec.transitions(s, a),
    },
  }
}
