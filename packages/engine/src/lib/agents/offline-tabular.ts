/**
 * Offline learning on tabular problems, from a fixed dataset of transitions whose states and actions are indices: the
 * count model of the dataset as a {@link TabularMdp} with a stated rule for the pairs the data never tried
 * (`empiricalMdp`, which exact solvers such as `valueIteration` then run on), tabular implicit Q-learning, whose
 * backups only ever read pairs that are in the data, and behaviour cloning by counting. They are the small, exact
 * counterparts of the neural `iql` and `behaviourCloning`, for figures and for checking those.
 */

import { type Json, OmaiError } from '../base/index.ts'
import type { TabularMdp } from '../rl/index.ts'
import { expectile } from '../stats/index.ts'
import {
  add,
  arange,
  argmax,
  bincount,
  cast,
  div,
  equal,
  floorDiv,
  fromStorage,
  greater,
  isfinite,
  log,
  max,
  maximum,
  mul,
  oneHot,
  primalOf,
  reshape,
  sub,
  sum,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  toleranceStop,
} from '../trace/index.ts'
import { datasetEpisodes, type TransitionDataset } from './offline.ts'

/** What a state-action pair the data never tried does in {@link empiricalMdp}. */
export type UnseenRule = 'terminate' | 'selfLoop' | { readonly reward: number }

/** The size of the tabular problem a dataset lives in. */
export interface TabularShape {
  /** States are the integers `0 ... nStates - 1`. */
  readonly nStates: number
  /** Actions are the integers `0 ... nActions - 1`. */
  readonly nActions: number
}

/** Options of {@link empiricalMdp}. */
export interface EmpiricalMdpOptions extends TabularShape {
  /** The discount of the MDP. */
  readonly gamma: number
  /**
   * What a pair the data never tried does: `'terminate'` (the default) ends the episode with reward 0, `{ reward }`
   * ends it with that reward (a penalty makes the model pessimistic about what it has not seen), and `'selfLoop'`
   * stays in the state with reward 0.
   */
  readonly unseen?: UnseenRule
}

/** The counts of a dataset by pair `s * nActions + a`. */
interface Counts {
  /** Transitions of each pair, `[nStates * nActions]`. */
  readonly n: Value
  /** Their summed rewards. */
  readonly reward: Value
  /** The ones that did not terminate, by pair and next state, `[nStates * nActions, nStates]`. */
  readonly next: Value
  /** The ones that terminated, by pair. */
  readonly ended: Value
  /** The pair of each transition, the next state of each and whether it continued (1) or terminated (0). */
  readonly pairOf: readonly number[]
  readonly nextOf: readonly number[]
  readonly liveOf: readonly number[]
}

function indexOf(x: number, size: number, what: string): number {
  if (!(Number.isInteger(x) && x >= 0 && x < size))
    throw new OmaiError('value', `${what} ${x} is not in 0 ... ${size - 1}`)
  return x
}

function checkShape(shape: TabularShape, who: string): void {
  if (
    !(Number.isInteger(shape.nStates) && shape.nStates >= 1 && Number.isInteger(shape.nActions) && shape.nActions >= 1)
  )
    throw new OmaiError('value', `${who}: nStates and nActions must be positive integers`)
}

/** Count a dataset by pair: transitions, rewards, next states and terminations. */
function countsOf(dataset: TransitionDataset<number, number>, shape: TabularShape, who: string): Counts {
  checkShape(shape, who)
  if (dataset.length === 0) throw new OmaiError('value', `${who}: the dataset is empty`)
  const { nStates: S, nActions: A } = shape
  const pairs = dataset.map(
    (t) => indexOf(t.observation, S, `${who}: state`) * A + indexOf(t.action, A, `${who}: action`),
  )
  const nexts = dataset.map((t) => indexOf(t.nextObservation, S, `${who}: next state`))
  const successor = nexts.map((next, i) => (pairs[i] ?? 0) * S + next)
  const P = S * A
  return {
    pairOf: pairs,
    nextOf: nexts,
    liveOf: dataset.map((t) => (t.terminated ? 0 : 1)),
    n: cast(bincount(pairs, P), 'float64'),
    reward: bincount(
      pairs,
      P,
      dataset.map((t) => t.reward),
    ),
    next: reshape(
      bincount(
        successor,
        P * S,
        dataset.map((t) => (t.terminated ? 0 : 1)),
      ),
      [P, S],
    ),
    ended: bincount(
      pairs,
      P,
      dataset.map((t) => (t.terminated ? 1 : 0)),
    ),
  }
}

const flat = (v: Value): Float64Array => Float64Array.from(toFlat(primalOf(v)))

/**
 * The count model of a dataset of transitions as a tabular MDP: the transition probabilities of a state-action pair
 * are the shares of its transitions that went to each next state or ended the episode, and its reward is their mean
 * reward. A pair the data never tried has no estimate; the `unseen` rule says what it does (end the episode, end it
 * with a penalty, or stay put). The start distribution is the shares of the episodes' first states. Any solver of
 * `rl` then runs on it, `valueIteration` for the naive offline value iteration, for instance, which values the
 * actions the data never tried by the rule and not by what they would have done.
 *
 * @param dataset - Transitions in collection order, with states and actions as indices; a `terminated` transition ends
 *   the episode, a `truncated` one continues into its next state.
 * @param options - `nStates`, `nActions`, `gamma` and the `unseen` rule (default `'terminate'`).
 * @returns The MDP and `counts`, the number of transitions of each pair `s * nActions + a`.
 * @throws OmaiError with code `value` for an empty dataset, a state or action outside the sizes or a non-finite penalty.
 * @concept offline-rl
 * @index function The count model of a transition dataset as a tabular MDP.
 * @example
 * ```ts
 * import { empiricalMdp } from 'omai-engine/agents'
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 1, terminated: false, truncated: false }
 * const data = [t, { ...t, observation: 1, nextObservation: 0, reward: 0 }, { ...t, nextObservation: 0, reward: 3 }]
 * const mdp = empiricalMdp(data, { nStates: 2, nActions: 2, gamma: 0.9 })
 * Array.from(mdp.rewards) // => [2, 0, 0, 0]
 * ```
 */
export function empiricalMdp(
  dataset: TransitionDataset<number, number>,
  options: EmpiricalMdpOptions,
): TabularMdp & { readonly counts: Float64Array } {
  const { nStates: S, nActions: A, gamma } = options
  const rule = options.unseen ?? 'terminate'
  if (typeof rule === 'object' && !Number.isFinite(rule.reward))
    throw new OmaiError('value', 'empiricalMdp: the unseen reward must be finite')
  if (rule !== 'terminate' && rule !== 'selfLoop' && typeof rule !== 'object')
    throw new OmaiError('value', `empiricalMdp: unknown unseen rule ${String(rule)}`)
  const c = countsOf(dataset, options, 'empiricalMdp')
  const P = S * A
  const seen = greater(c.n, 0)
  const denominator = maximum(c.n, 1)
  const observed = div(c.next, reshape(denominator, [P, 1]))
  const ended = div(c.ended, denominator)
  const meanReward = div(c.reward, denominator)
  const loops = oneHot(cast(floorDiv(arange(P), A), 'int32'), S)
  const stays = rule === 'selfLoop'
  const penalty = typeof rule === 'object' ? rule.reward : 0
  const transitions = where(reshape(seen, [P, 1]), observed, stays ? loops : 0)
  const terminal = where(seen, ended, stays ? 0 : 1)
  const rewards = where(seen, meanReward, penalty)
  const starts = datasetEpisodes(dataset).map((e) => (e[0] as { observation: number }).observation)
  const initial = div(bincount(starts, S), starts.length)
  return {
    nStates: S,
    nActions: A,
    transitions: flat(transitions),
    terminal: flat(terminal),
    rewards: flat(rewards),
    initial: flat(initial),
    gamma,
    counts: flat(c.n),
  }
}

/** Options of {@link tabularIql}. */
export interface TabularIqlOptions extends TabularShape {
  /** The discount. */
  readonly gamma: number
  /** The expectile of the value, strictly between 0 and 1: 0.5 is on-policy evaluation, towards 1 the best action in the data. */
  readonly tau: number
  /** The inverse temperature of the advantage weighting in the extracted policy. */
  readonly beta: number
  /** The most backups (default 100). */
  readonly iterations?: number
  /** Stop when no state value changes by more than this (default 1e-12). */
  readonly tol?: number
}

/** The state of {@link tabularIqlAlgorithm}: the action values, the state values and the last change. */
export interface TabularIqlState {
  /** `Q[s * nActions + a]`, zero for a pair the data never tried. */
  readonly Q: Float64Array
  readonly V: Float64Array
  readonly delta: number
  readonly iteration: number
}

/** The result of {@link tabularIql}. */
export interface TabularIqlResult {
  readonly Q: Float64Array
  readonly V: Float64Array
  /** The advantage-weighted policy, one action per state (action 0 where the data has none). */
  readonly policy: number[]
  readonly iterations: number
}

/**
 * The advantage-weighted extraction: the action in the data that maximises `log n(s, a) + beta (Q(s, a) - V(s))`. Where
 * V(s) is infinite it is left out (it is one number for the whole state, so it moves no choice), and where every action
 * in the data is worth -Infinity the most frequent one is taken.
 */
function extractPolicy(n: TensorLike, Q: TensorLike, V: TensorLike, S: number, A: number, beta: number): number[] {
  const counts = reshape(n, [S, A])
  const logCounts = log(maximum(counts, 1))
  const value = reshape(V, [S, 1])
  const advantage = sub(reshape(Q, [S, A]), where(isfinite(value), value, 0))
  const weighted = beta === 0 ? logCounts : add(logCounts, mul(advantage, beta))
  const inData = greater(counts, 0)
  const score = where(inData, weighted, Number.NEGATIVE_INFINITY)
  const forbidden = equal(max(score, 1, true), Number.NEGATIVE_INFINITY)
  return toFlat(primalOf(argmax(where(forbidden, where(inData, logCounts, Number.NEGATIVE_INFINITY), score), 1)))
}

/** What {@link tabularIqlAlgorithm} writes. */
export interface TabularIqlChannels {
  readonly delta: RealSteps
  readonly V: TensorSteps<'float64'>
}

/**
 * The channels of {@link tabularIqlAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { tabularIqlChannels } from 'omai-engine/agents'
 * Object.keys(tabularIqlChannels) // => ['delta', 'V']
 * ```
 */
export const tabularIqlChannels: ChannelTable<TabularIqlChannels> = {
  delta: stepChannels.real('largest change in the state values', 'lower'),
  V: stepChannels.float64('state values', 'states'),
}

/**
 * Tabular implicit Q-learning (Kostrikov, Nair and Levine 2021) as an {@link Algorithm}, one backup per step: the
 * action value of a pair is the mean of `r + gamma V(s')` over the pair's transitions in the dataset (no bootstrap
 * after a termination), and the value of a state is the `tau`-expectile of the action values over the actions the
 * data took there, weighted by how often. A pair that is not in the data is never evaluated, which is what keeps the
 * values from imagining what an action the behaviour never took would do.
 *
 * A reward of -Infinity (a forbidden action) makes the value of its pair, and of every state whose data hold it,
 * -Infinity; the other states are unaffected unless a transition leads there.
 *
 * @param dataset - Transitions with states and actions as indices.
 * @param options - Sizes, `gamma`, `tau`, `beta`, `iterations` and `tol`.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for an empty dataset, an index outside the sizes or a `tau` outside (0, 1).
 * @concept offline-rl
 * @index algorithm Tabular implicit Q-learning: in-sample expectile backups on a transition dataset.
 * @example
 * ```ts
 * import { tabularIqlAlgorithm } from 'omai-engine/agents'
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 0, terminated: true, truncated: false }
 * tabularIqlAlgorithm([t], { nStates: 1, nActions: 1, gamma: 0.9, tau: 0.7, beta: 1 }).name // => 'tabularIql'
 * ```
 */
export function tabularIqlAlgorithm(
  dataset: TransitionDataset<number, number>,
  options: TabularIqlOptions,
): Algorithm<TabularIqlState, keyof TabularIqlChannels> {
  return iqlOn(countsOf(dataset, options, 'tabularIql'), options)
}

/** The algorithm of {@link tabularIqlAlgorithm} on counted data. */
function iqlOn(c: Counts, options: TabularIqlOptions): Algorithm<TabularIqlState> {
  const { nStates: S, nActions: A, gamma, tau } = options
  if (!(tau > 0 && tau < 1))
    throw new OmaiError('value', `tabularIql: tau must lie strictly between 0 and 1, got ${tau}`)
  const tol = options.tol ?? 1e-12
  const P = S * A
  // The weight of each pair's transitions in a state's value, and which states have any data at all.
  const weights = reshape(c.n, [S, A])
  const hasData = toFlat(greater(sum(weights, 1), 0))
  // The backup is a sparse sum over the dataset's transitions, so it runs on the plain buffers (the table is small
  // and the step is repeated, which is where the dozens of tensor operations of the same arithmetic cost the most).
  const count = flat(c.n)
  const reward = flat(c.reward)
  const { pairOf, nextOf, liveOf } = c
  // With an infinite reward a value may become infinite in one step; with finite ones that is an overflow.
  const unbounded = reward.some((r) => !Number.isFinite(r))
  return {
    name: 'tabularIql',
    config: { nStates: S, nActions: A, gamma, tau, beta: options.beta, tol } as Json,
    schema: channels({
      metrics: { delta: { description: tabularIqlChannels.delta.description, direction: 'lower', quantity: 'change' } },
      tensors: { V: { role: 'state', description: tabularIqlChannels.V.description, shape: [S] } },
    }),
    init: () => ({ Q: new Float64Array(P), V: new Float64Array(S), delta: Number.POSITIVE_INFINITY, iteration: 0 }),
    step: (s) => {
      // The mean of r + gamma V(s') over the transitions of a pair, with no bootstrap after a termination.
      const bootstrap = new Float64Array(P)
      for (let i = 0; i < pairOf.length; i++) {
        const p = pairOf[i] as number
        // Skipped, not multiplied by 0: the value of the next state may be -Infinity.
        if (liveOf[i] === 1) bootstrap[p] = (bootstrap[p] as number) + (s.V[nextOf[i] as number] as number)
      }
      const Q = new Float64Array(P)
      for (let p = 0; p < P; p++) {
        const n = count[p] as number
        const future = gamma === 0 ? 0 : (bootstrap[p] as number) * gamma
        if (n > 0) Q[p] = ((reward[p] as number) + future) / n
      }
      // A state with no data has no expectile (NaN): its value is 0.
      const values = flat(expectile(fromStorage(Q, [S, A], 'float64'), tau, { weights, axis: 1 }))
      let delta = 0
      for (const [i, v] of values.entries()) {
        values[i] = hasData[i] === 1 ? v : 0
        // An infinite value that stays as it was has not changed.
        if (values[i] !== (s.V[i] ?? 0)) delta = Math.max(delta, Math.abs((values[i] as number) - (s.V[i] ?? 0)))
      }
      return { Q, V: values, delta, iteration: s.iteration + 1 }
    },
    done: (s) => {
      if (s.iteration > 0 && (Number.isNaN(s.delta) || (!unbounded && divergedIfNotFinite(s.delta)))) return 'diverged'
      if (s.iteration >= (options.iterations ?? 100)) return 'completed'
      return s.delta < tol ? 'converged' : undefined
    },
    reason: (s, _t, status) => {
      if (status === 'converged')
        return toleranceStop('the largest change of a state value fell below the tolerance', s.delta, tol)
      return status === 'completed' ? `all ${options.iterations ?? 100} iterations are done` : undefined
    },
    observe: (s) => ({
      metrics: s.iteration === 0 ? {} : { delta: s.delta },
      tensors: { V: { role: 'state', value: s.V } },
    }),
  }
}

/**
 * Tabular implicit Q-learning on a dataset, run to convergence ({@link tabularIqlAlgorithm}), with the policy it
 * extracts: among the actions the data took in a state, the one that maximises `log n(s, a) + beta (Q(s, a) - V(s))`,
 * the mode of the behaviour policy weighted by the exponentiated advantage. Small `beta` stays with what the
 * behaviour did most, large `beta` follows the advantage.
 *
 * @param dataset - Transitions with states and actions as indices.
 * @param options - Sizes, `gamma`, `tau`, `beta`, `iterations` and `tol`.
 * @returns The action values, state values, policy and the backups made.
 * @throws OmaiError with code `value` for an empty dataset, an index outside the sizes or a `tau` outside (0, 1).
 * @concept offline-rl
 * @index function Tabular implicit Q-learning on a transition dataset, with its policy.
 * @example
 * ```ts
 * import { tabularIql } from 'omai-engine/agents'
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 1, terminated: true, truncated: false }
 * const data = [t, { ...t, action: 1, reward: 3 }]
 * tabularIql(data, { nStates: 2, nActions: 2, gamma: 0.9, tau: 0.9, beta: 5 }).policy // => [1, 0]
 * ```
 */
export function tabularIql(
  dataset: TransitionDataset<number, number>,
  options: TabularIqlOptions & TraceTarget,
): TabularIqlResult {
  const counts = countsOf(dataset, options, 'tabularIql')
  const { n } = counts
  const { tracer, policy: trace, parent } = options
  const { state } = runAlgorithm(iqlOn(counts, options), {
    maxSteps: options.iterations ?? 100,
    ...(tracer === undefined ? {} : { tracer }),
    ...(trace === undefined ? {} : { policy: trace }),
    ...(parent === undefined ? {} : { parent }),
  })
  const policy = extractPolicy(n, state.Q, state.V, options.nStates, options.nActions, options.beta)
  return { Q: state.Q, V: state.V, policy, iterations: state.iteration }
}

/**
 * Behaviour cloning by counting: in every state the action the dataset took most often (the first of equals), and
 * action 0 where the dataset has no transition.
 *
 * @param dataset - Transitions with states and actions as indices.
 * @param shape - `nStates` and `nActions`.
 * @returns One action per state.
 * @throws OmaiError with code `value` for an empty dataset or an index outside the sizes.
 * @concept offline-rl
 * @index function Behaviour cloning of a tabular dataset: the most frequent action in each state.
 * @example
 * ```ts
 * import { tabularBehaviourCloning } from 'omai-engine/agents'
 * const t = { observation: 0, action: 1, reward: 0, nextObservation: 0, terminated: false, truncated: false }
 * tabularBehaviourCloning([t, t, { ...t, action: 0 }], { nStates: 2, nActions: 2 }) // => [1, 0]
 * ```
 */
export function tabularBehaviourCloning(dataset: TransitionDataset<number, number>, shape: TabularShape): number[] {
  const { n } = countsOf(dataset, shape, 'tabularBehaviourCloning')
  return toFlat(primalOf(argmax(reshape(n, [shape.nStates, shape.nActions]), 1)))
}
