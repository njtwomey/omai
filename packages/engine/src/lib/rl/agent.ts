/**
 * The agent contract of reinforcement learning: policies, transitions, and agents as pure functions over an explicit
 * learning state (`act` explores, `learn` folds in a transition, a greedy policy evaluates). Also the frozen behaviour
 * and greedy policies of an agent, a non-learning agent that follows a fixed policy for baselines, and the two steps a
 * loop takes so that an agent's switched-on channels are written (see `observableAgent`).
 */

import type { Json } from '../base/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import type { ChannelSources, ChannelTable, LogContext, LogSpec, MetricChannel } from '../trace/index.ts'

/** A policy: an action for an observation (and a key, for stochastic policies). */
export type Policy<O, A> = (observation: O, key: Key) => A

/**
 * A policy that remembers the episode so far, as pure functions over its memory: what a recurrent agent acts with, since
 * its action depends on more than the last observation.
 *
 * @concept agents
 */
export interface MemoryPolicy<O, A, M = unknown> {
  /** The memory before the first observation of an episode. */
  start(): M
  /** The action for an observation, and the memory after seeing it. */
  step(memory: M, observation: O, key: Key): { readonly action: A; readonly memory: M }
}

/** One step of experience, as agents learn from it. */
export interface Transition<O, A> {
  readonly observation: O
  readonly action: A
  readonly reward: number
  readonly nextObservation: O
  /** The episode reached a terminal state (no bootstrapping from `nextObservation`). */
  readonly terminated: boolean
  /** The episode was cut short (bootstrap from `nextObservation`, then reset). */
  readonly truncated: boolean
  readonly info?: Readonly<Record<string, Json>>
}

/**
 * A learning agent as pure functions over an explicit state `G` (parameters, optimiser state, buffers, counters): `act`
 * chooses an exploratory action, `learn` folds one transition into the state, and `greedy` is the action the agent
 * would take when evaluated. Agents never mutate their state, so a run can be checkpointed and replayed from any step.
 * `stats` reports what the agent wants traced (epsilon, losses, TD errors), declared in `metrics`.
 *
 * @concept agents
 */
export interface Agent<G, O, A> {
  readonly name: string
  readonly config: Json
  /** The metric channels `stats` reports. */
  readonly metrics?: Readonly<Record<string, MetricChannel>>
  init(key: Key): G
  act(state: G, observation: O, key: Key): A
  learn(state: G, transition: Transition<O, A>, key: Key): G
  greedy(state: G, observation: O): A
  /**
   * The greedy policy of an agent with a memory, which a loop evaluates it with in place of `greedy`: `greedy` sees only
   * the memory of the episode the agent is in.
   */
  memoryPolicy?(state: G): MemoryPolicy<O, A>
  stats?(state: G): Readonly<Record<string, number>>
  /** What a loop writes of this agent: there only while some of its typed channels are switched on. */
  readonly recording?: AgentRecording<G, O, A>
}

/**
 * The channels of an agent that are switched on, as a loop writes them. `observableAgent` makes one; a loop goes through
 * {@link actAndRecord} and {@link learnAndRecord}.
 */
export interface AgentRecording<G, O, A> {
  /** Every channel of the agent. */
  readonly table: ChannelTable<unknown>
  /** The subscription of each channel switched on. */
  readonly logs: Readonly<Record<string, LogSpec>>
  /** The contract entries of the channels switched on, for the schema of a loop. */
  readonly sources: ChannelSources<string>
  /** The action `agent.act` gives, with what lies behind it written. */
  act(agent: Agent<G, O, A>, state: G, observation: O, key: Key, ctx: Pick<LogContext, 'wants' | 'log'>): A
  /** The state `agent.learn` gives, with what the step learnt written. */
  learn(
    agent: Agent<G, O, A>,
    state: G,
    transition: Transition<O, A>,
    key: Key,
    ctx: Pick<LogContext, 'wants' | 'log'>,
  ): G
}

/**
 * `agent.act` in a run: the same action from the same key, and the agent's switched-on act channels written beside it.
 * Every loop that runs an agent it was handed takes its actions through this.
 *
 * @param agent - The agent.
 * @param state - The agent state.
 * @param observation - The observation.
 * @param key - The key `act` would take.
 * @param ctx - The log context of the step.
 * @returns The action.
 * @concept agents
 * @example
 * ```ts
 * import { actAndRecord, policyAgent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const ctx = { wants: () => false, log: () => {} }
 * actAndRecord(policyAgent((o: number) => o + 1), null, 1, key(0), ctx) // => 2
 * ```
 */
export function actAndRecord<G, O, A>(
  agent: Agent<G, O, A>,
  state: G,
  observation: O,
  key: Key,
  ctx: Pick<LogContext, 'wants' | 'log'>,
): A {
  return agent.recording === undefined
    ? agent.act(state, observation, key)
    : agent.recording.act(agent, state, observation, key, ctx)
}

/**
 * `agent.learn` in a run: the same state, and the agent's switched-on learn channels written beside it. Every loop that
 * runs an agent it was handed lets it learn through this.
 *
 * @param agent - The agent.
 * @param state - The agent state.
 * @param transition - What happened.
 * @param key - The key `learn` would take.
 * @param ctx - The log context of the step.
 * @returns The new state.
 * @concept agents
 * @example
 * ```ts
 * import { learnAndRecord, policyAgent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const t = { observation: 0, action: 1, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * const ctx = { wants: () => false, log: () => {} }
 * learnAndRecord(policyAgent((o: number) => o + 1), null, t, key(0), ctx) // => null
 * ```
 */
export function learnAndRecord<G, O, A>(
  agent: Agent<G, O, A>,
  state: G,
  transition: Transition<O, A>,
  key: Key,
  ctx: Pick<LogContext, 'wants' | 'log'>,
): G {
  return agent.recording === undefined
    ? agent.learn(state, transition, key)
    : agent.recording.learn(agent, state, transition, key, ctx)
}

/**
 * The exploratory policy of an agent in a fixed state (its behaviour policy, frozen).
 *
 * @param agent - The agent.
 * @param state - The agent state.
 * @returns The policy `(observation, key) => agent.act(state, observation, key)`.
 * @concept agents
 * @example
 * ```ts
 * import { behaviourPolicy, type Agent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const always: Agent<null, number, number> = {
 *   name: 'always', config: {}, init: () => null, act: () => 1, learn: (s) => s, greedy: () => 1,
 * }
 * behaviourPolicy(always, null)(0, key(0)) // => 1
 * ```
 */
export function behaviourPolicy<G, O, A>(agent: Agent<G, O, A>, state: G): Policy<O, A> {
  return (observation, k) => agent.act(state, observation, k)
}

/**
 * The greedy (evaluation) policy of an agent in a fixed state.
 *
 * @param agent - The agent.
 * @param state - The agent state.
 * @returns The policy `(observation) => agent.greedy(state, observation)`.
 * @concept agents
 * @example
 * ```ts
 * import { greedyPolicyOf, type Agent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const echo: Agent<null, number, number> = {
 *   name: 'echo', config: {}, init: () => null, act: (_, o) => o, learn: (s) => s, greedy: (_, o) => o,
 * }
 * greedyPolicyOf(echo, null)(3, key(0)) // => 3
 * ```
 */
export function greedyPolicyOf<G, O, A>(agent: Agent<G, O, A>, state: G): Policy<O, A> {
  return (observation) => agent.greedy(state, observation)
}

/**
 * An agent that follows a fixed policy and never learns (for baselines and for evaluating hand-written controllers
 * with `trainAgent`).
 *
 * @param policy - The policy.
 * @param name - The agent's name (default `'policy'`).
 * @returns The agent; its state is `null`.
 * @concept agents
 * @index agent Agent following a fixed policy.
 * @example
 * ```ts
 * import { policyAgent } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const a = policyAgent((o: number) => o + 1)
 * a.act(a.init(key(0)), 1, key(1)) // => 2
 * ```
 */
export function policyAgent<O, A>(policy: Policy<O, A>, name = 'policy'): Agent<null, O, A> {
  return {
    name,
    config: {},
    init: () => null,
    act: (_, o, k) => policy(o, k),
    learn: (s) => s,
    // A fixed policy evaluated greedily is the same policy; a fixed key keeps it deterministic.
    greedy: (_, o) => policy(o, GREEDY_KEY),
  }
}

const GREEDY_KEY: Key = makeKey(0x67726565)
