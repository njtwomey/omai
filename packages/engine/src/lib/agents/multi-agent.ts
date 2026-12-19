/**
 * Multi-agent learning in competitive and general-sum games: independent learners (one single-agent learner per agent,
 * treating the others as part of the environment), minimax-Q for two-player zero-sum Markov games, self-play against a
 * pool of past snapshots, and neural fictitious self-play, whose average policies approach an equilibrium in turn-based
 * games such as poker.
 */

import { argmaxOf, type Json, meanOf, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { solveZeroSum } from '../games/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { mlp } from '../nn/index.ts'
import { adam, type ParamTree } from '../optim/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  type AecEnv,
  type Agent,
  type AgentObserved,
  type AgentRecording,
  actAndRecord,
  aecSingleAgentView,
  behaviourPolicy,
  type Env,
  greedyPolicyOf,
  learnAndRecord,
  type NoAgentChannels,
  type ObservableAgent,
  observableAgent,
  type ParallelEnv,
  type PerAgent,
  type Policy,
  singleAgentView,
  type Transition,
  trainAgent,
} from '../rl/index.ts'
import type { Space } from '../space/index.ts'
import { fromStorage, fromVector, softmax, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type ChannelTable,
  type CountSteps,
  channels,
  defaultLogContext,
  divergedIfNotFinite,
  type LogContext,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  recordedRun,
  runAlgorithm,
  type StepContext,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
  type WrittenChoices,
  withContract,
} from '../trace/index.ts'
import { actionCount, gradientNormMetric, gradientStep, rowsTensor } from './_common.ts'
import {
  encodedSize,
  encodeObservation,
  observationKey,
  type Reservoir,
  randomIndex,
  reservoir,
  reservoirAdd,
  reservoirDraws,
  sampleIndex,
  type TabularQ,
  type TabularQOptions,
  type TabularQState,
  tabularQ,
} from './_multi-agent.ts'
import { type DqnActChannels, type DqnLearnChannels, type DqnOptions, type DqnState, dqn } from './value-based.ts'

/** What a multi-agent learner needs from an environment: its agents and their spaces (any `ParallelEnv`). */
export interface MultiAgentSpaces {
  readonly possibleAgents: readonly string[]
  readonly observationSpaces: PerAgent<Space>
  readonly actionSpaces: PerAgent<Space>
}

/** A joint transition of `jointEnv`, seen by one agent: its observation, action, own reward and flags. */
function agentTransition<O, A>(t: Transition<PerAgent<O>, PerAgent<A>>, agent: string): Transition<O, A> | undefined {
  const rewards = t.info?.['rewards'] as Readonly<Record<string, number>> | undefined
  if (rewards !== undefined && !(agent in rewards)) return undefined
  const terminations = t.info?.['terminations'] as Readonly<Record<string, boolean>> | undefined
  const truncations = t.info?.['truncations'] as Readonly<Record<string, boolean>> | undefined
  const observation = t.observation[agent]
  const action = t.action[agent]
  if (observation === undefined || action === undefined) return undefined
  return {
    observation,
    action,
    reward: rewards?.[agent] ?? t.reward,
    nextObservation: t.nextObservation[agent] ?? observation,
    terminated: terminations?.[agent] ?? t.terminated,
    truncated: truncations?.[agent] ?? t.truncated,
  }
}

const runOptions = (o: Partial<Omit<RunOptions, 'maxSteps'>>): Partial<RunOptions> => ({
  ...(o.seed === undefined ? {} : { seed: o.seed }),
  ...(o.key === undefined ? {} : { key: o.key }),
  ...(o.tracer === undefined ? {} : { tracer: o.tracer }),
  ...(o.policy === undefined ? {} : { policy: o.policy }),
  ...(o.runId === undefined ? {} : { runId: o.runId }),
  ...(o.parent === undefined ? {} : { parent: o.parent }),
})

// ---------------------------------------------------------------------------------------- independent learners

/** Options of {@link independentLearners}. */
export interface IndependentLearnersOptions<O, A> extends TabularQOptions {
  /** A learner per agent (default tabular Q-learning with the tabular options). */
  readonly learner?: (agent: string) => Agent<unknown, O, A>
}

/** A value per agent at each step. */
type ByAgent<V> = Stepped<readonly Readonly<Record<string, V>>[]>

/**
 * What a learning step of {@link independentLearners} can report with its tabular learners: a family each, one path per
 * agent (`learn/values/player_0`), since the agents are the environment's.
 */
export interface IndependentLearnChannels {
  readonly 'learn/values/*': ByAgent<Tensor<'float64'>>
  readonly 'learn/td-error/*': ByAgent<number>
}

/** What lies behind a joint action of {@link independentLearners} with its tabular learners, a path per agent. */
export interface IndependentActChannels {
  readonly 'act/values/*': ByAgent<Tensor<'float64'>>
  readonly 'act/explored/*': ByAgent<number>
}

const independentLearnChannels: ChannelTable<IndependentLearnChannels> = {
  'learn/values/*': stepChannel(
    'the action values of the observation each agent left, after its update',
    valueTypes.map(valueTypes.float64(['actions'])),
  ),
  'learn/td-error/*': stepChannel('the TD error of the update of each agent', valueTypes.map(valueTypes.real())),
}

const independentActChannels: ChannelTable<IndependentActChannels> = {
  'act/values/*': stepChannel(
    'the action values each agent chose from',
    valueTypes.map(valueTypes.float64(['actions'])),
  ),
  'act/explored/*': stepChannel(
    '1 for an agent whose action was drawn at random, 0 for the one of largest value',
    valueTypes.map(valueTypes.integer()),
  ),
}

/** `f` for every agent that has an observation and a learner, by agent. */
function eachAgent<L, O, T>(
  agents: readonly string[],
  learners: Readonly<Record<string, L>>,
  observations: PerAgent<O>,
  f: (learner: L, agent: string, observation: O, i: number) => T,
): Record<string, T> {
  const out: Record<string, T> = {}
  for (const [i, a] of agents.entries()) {
    const o = observations[a]
    const l = learners[a]
    if (o !== undefined && l !== undefined) out[a] = f(l, a, o, i)
  }
  return out
}

/** The joint state after each agent that took part in the joint transition has learnt from its own part of it. */
function learnEach<G, O, A>(
  agents: readonly string[],
  learners: Readonly<Record<string, Agent<G, O, A>>>,
  s: PerAgent<G>,
  t: Transition<PerAgent<O>, PerAgent<A>>,
  k: Key,
): PerAgent<G> {
  const next: Record<string, G> = { ...s }
  for (const [i, a] of agents.entries()) {
    const own = agentTransition(t, a)
    const l = learners[a]
    if (own !== undefined && l !== undefined) next[a] = l.learn(s[a] as G, own, foldIn(k, i))
  }
  return next
}

function independentTabular<O>(
  env: MultiAgentSpaces,
  options: TabularQOptions,
): ObservableAgent<PerAgent<unknown>, PerAgent<O>, PerAgent<number>, IndependentLearnChannels, IndependentActChannels> {
  const agents = env.possibleAgents
  const learners: Readonly<Record<string, TabularQ>> = Object.fromEntries(
    agents.map((a) => [a, tabularQ(actionCount(env.actionSpaces[a] as Space, 'independentLearners'), options)]),
  )
  /** The values of a family, over the agents that took part in a joint transition. */
  const updated = <T>(
    t: Transition<PerAgent<O>, PerAgent<number>>,
    f: (learner: TabularQ, agent: string, own: Transition<O, number>) => T,
  ): Record<string, T> => {
    const out: Record<string, T> = {}
    for (const a of agents) {
      const own = agentTransition(t, a)
      const l = learners[a]
      if (own !== undefined && l !== undefined) out[a] = f(l, a, own)
    }
    return out
  }
  return observableAgent<
    PerAgent<TabularQState>,
    PerAgent<O>,
    PerAgent<number>,
    IndependentLearnChannels,
    IndependentActChannels
  >({
    name: 'independentLearners',
    config: { agents: [...agents], learner: 'tabularQ' } as Json,
    init: (k) => Object.fromEntries(agents.map((a, i) => [a, (learners[a] as TabularQ).init(foldIn(k, i))])),
    channels: { learn: independentLearnChannels, act: independentActChannels },
    decide: (s, obs, k, step) => ({
      action: step('action', () =>
        eachAgent(agents, learners, obs, (l, a, o, i) => l.act(s[a] as TabularQState, o, foldIn(k, i))),
      ),
      channels: {
        'act/values/*': step('act/values/*', () =>
          eachAgent(agents, learners, obs, (l, a, o) => fromVector(l.values(s[a] as TabularQState, o))),
        ),
        'act/explored/*': step('act/explored/*', () =>
          eachAgent(agents, learners, obs, (l, a, _o, i) => Number(l.explored(s[a] as TabularQState, foldIn(k, i)))),
        ),
      },
    }),
    report: (s, t, previous) => ({
      'learn/values/*': () => updated(t, (l, a, own) => fromVector(l.values(s[a] as TabularQState, own.observation))),
      'learn/td-error/*': () => updated(t, (l, a, own) => l.tdError(previous[a] as TabularQState, own)),
    }),
    greedy: (s, obs) => eachAgent(agents, learners, obs, (l, a, o) => l.greedy(s[a] as TabularQState, o)),
    learn: (s, t, k) => learnEach(agents, learners, s, t, k),
  })
}

/**
 * Independent learners (Tan 1993): one single-agent learner per agent, each treating the others as part of the
 * environment and learning from its own reward. Runs on `jointEnv(parallelEnv)` with `trainAgent`; each agent's
 * transition comes from the joint one (its observation, action and the reward in `info.rewards`). The default
 * learner is tabular Q-learning on the observations used as table keys; pass `learner` for DQN or anything else.
 *
 * With the tabular learners it has typed channels, each a family with a path per agent (`learn/values/*`,
 * `act/explored/*`). With a `learner` factory it is a plain agent: the learners' own channels are not carried.
 *
 * @param env - The parallel environment (its agents and spaces).
 * @param options - The learner factory, or the tabular Q-learning options.
 * @returns The joint agent; its state holds every agent's learner state.
 * @concept multi-agent-learning
 * @index agent Independent multi-agent learners.
 * @example
 * ```ts
 * import { independentLearners } from 'omai-engine/agents'
 * import { matrixGame } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = independentLearners(matrixGame.create())
 * Object.keys(agent.init(key(0))) // => ['player_0', 'player_1']
 * Object.keys(agent.channels.act) // => ['act/values/*', 'act/explored/*']
 * ```
 */
export function independentLearners<O = unknown, A extends number = number>(
  env: MultiAgentSpaces,
  options?: TabularQOptions & { readonly learner?: never },
): ObservableAgent<PerAgent<unknown>, PerAgent<O>, PerAgent<A>, IndependentLearnChannels, IndependentActChannels>
export function independentLearners<O = unknown, A = number>(
  env: MultiAgentSpaces,
  options: IndependentLearnersOptions<O, A>,
): Agent<PerAgent<unknown>, PerAgent<O>, PerAgent<A>>
export function independentLearners<O, A>(
  env: MultiAgentSpaces,
  options: IndependentLearnersOptions<O, A> = {},
):
  | Agent<PerAgent<unknown>, PerAgent<O>, PerAgent<A>>
  | ObservableAgent<
      PerAgent<unknown>,
      PerAgent<O>,
      PerAgent<number>,
      IndependentLearnChannels,
      IndependentActChannels
    > {
  checkOptions('independentLearners', options, {
    learner: 'any',
    alpha: 'number',
    gamma: 'number',
    epsilonStart: 'number',
    epsilonEnd: 'number',
    explorationSteps: 'number',
    initialValue: 'number',
  })
  const { learner, ...tabular } = options
  if (learner === undefined) return independentTabular<O>(env, tabular)
  const agents = env.possibleAgents
  const learners: Readonly<Record<string, Agent<unknown, O, A>>> = Object.fromEntries(
    agents.map((a) => [a, learner(a)]),
  )
  const own: Agent<PerAgent<unknown>, PerAgent<O>, PerAgent<A>> = {
    name: 'independentLearners',
    config: { agents: [...agents], learner: 'custom' } as Json,
    init: (k) => Object.fromEntries(agents.map((a, i) => [a, learners[a]?.init(foldIn(k, i))])),
    act: (s, obs, k) => eachAgent(agents, learners, obs, (l, a, o, i) => l.act(s[a], o, foldIn(k, i))),
    greedy: (s, obs) => eachAgent(agents, learners, obs, (l, a, o) => l.greedy(s[a], o)),
    learn: (s, t, k) => learnEach(agents, learners, s, t, k),
  }
  return own
}

// -------------------------------------------------------------------------------------------------- minimax-Q

/** One agent's minimax-Q tables: `Q[s][a][o]`, the state values and the equilibrium strategies. */
export interface MinimaxQTables {
  readonly Q: Readonly<Record<string, readonly (readonly number[])[]>>
  readonly V: Readonly<Record<string, number>>
  readonly pi: Readonly<Record<string, readonly number[]>>
  readonly alpha: number
}

/** The state of {@link minimaxQ}: each agent's tables and the step count. */
export interface MinimaxQState {
  readonly tables: PerAgent<MinimaxQTables>
  readonly steps: number
}

/** Options of {@link minimaxQ}. */
export interface MinimaxQOptions {
  /** The initial step size (default 1) and its decay per update (default 0.999), down to `alphaMin` (default 0.01). */
  readonly alpha?: number
  readonly alphaDecay?: number
  readonly alphaMin?: number
  /** Discount (default 0.9). */
  readonly gamma?: number
  /** Probability of a uniformly random action (default 0.2, Littman's explor). */
  readonly explore?: number
}

/**
 * What a learning step of {@link minimaxQ} can report: for each agent that moved, the tables of the state it left after
 * the update, one path per agent (`learn/strategy/player_0`).
 */
export interface MinimaxQLearnChannels {
  readonly 'learn/q/*': ByAgent<Tensor<'float64'>>
  readonly 'learn/value/*': ByAgent<number>
  readonly 'learn/strategy/*': ByAgent<Tensor<'float64'>>
  readonly 'learn/td-error/*': ByAgent<number>
  readonly 'learn/alpha/*': ByAgent<number>
}

/** What lies behind a joint action of {@link minimaxQ}, a path per agent. */
export interface MinimaxQActChannels {
  readonly 'act/strategy/*': ByAgent<Tensor<'float64'>>
  readonly 'act/value/*': ByAgent<number>
  readonly 'act/explored/*': ByAgent<number>
}

const minimaxQLearnChannels: ChannelTable<MinimaxQLearnChannels> = {
  'learn/q/*': stepChannel(
    "Q of the state the agent left, over its action and the opponent's",
    valueTypes.map(valueTypes.float64(['actions', 'opponentActions'])),
  ),
  'learn/value/*': stepChannel('the value of the matrix game of that state', valueTypes.map(valueTypes.real())),
  'learn/strategy/*': stepChannel(
    'the mixed strategy that solves the matrix game of that state',
    valueTypes.map(valueTypes.float64(['actions'])),
  ),
  'learn/td-error/*': stepChannel('target less Q before the update', valueTypes.map(valueTypes.real())),
  'learn/alpha/*': stepChannel('the step size of the next update', valueTypes.map(valueTypes.real())),
}

const minimaxQActChannels: ChannelTable<MinimaxQActChannels> = {
  'act/strategy/*': stepChannel(
    'the mixed strategy the action is drawn from unless the agent explores',
    valueTypes.map(valueTypes.float64(['actions'])),
  ),
  'act/value/*': stepChannel('the value of the state, 0 before it is first learnt', valueTypes.map(valueTypes.real())),
  'act/explored/*': stepChannel('1 for a uniformly random action', valueTypes.map(valueTypes.integer())),
}

/**
 * Minimax-Q (Littman 1994) for two-player zero-sum Markov games: each agent learns `Q(s, a, o)` over its own action
 * `a` and the opponent's `o` from its own reward, `Q(s, a, o) <- (1 - alpha) Q + alpha (r + gamma V(s'))`, and at
 * every update solves the matrix game `max_pi min_o sum_a pi(a) Q(s, a, o)` for its strategy `pi(s)` and value
 * `V(s)`. It acts by `pi(s)`, with probability `explore` uniformly; `greedy` plays the most probable action of
 * `pi(s)` (read the mixed strategy with {@link minimaxQStrategy}). The matrix games are solved exactly by linear
 * programming (`games.solveZeroSum`). Runs on `jointEnv` of a two-agent
 * `ParallelEnv` with discrete actions; observations are table keys. Its typed channels are families with a path per
 * agent.
 *
 * @param env - The two-agent parallel environment.
 * @param options - Step sizes, discount and exploration.
 * @returns The joint agent (both players learn by minimax-Q).
 * @throws OmaiError with code `value` unless there are exactly two agents with discrete actions.
 * @concept multi-agent-learning
 * @index agent Minimax-Q for zero-sum Markov games.
 * @example
 * ```ts
 * import { minimaxQ } from 'omai-engine/agents'
 * import { matrixGame } from 'omai-engine/environments'
 * minimaxQ(matrixGame.create({ game: 'matchingPennies' })).name // => 'minimaxQ'
 * ```
 */
export function minimaxQ(
  env: MultiAgentSpaces,
  options: MinimaxQOptions = {},
): ObservableAgent<MinimaxQState, PerAgent<unknown>, PerAgent<number>, MinimaxQLearnChannels, MinimaxQActChannels> {
  checkOptions('minimaxQ', options, {
    alpha: 'number',
    alphaDecay: 'number',
    alphaMin: 'number',
    gamma: 'number',
    explore: 'number',
  })
  if (env.possibleAgents.length !== 2) throw new OmaiError('value', 'minimaxQ: needs exactly two agents')
  const [p0, p1] = env.possibleAgents as [string, string]
  const n: Record<string, number> = {
    [p0]: actionCount(env.actionSpaces[p0] as Space, 'minimaxQ'),
    [p1]: actionCount(env.actionSpaces[p1] as Space, 'minimaxQ'),
  }
  const opponent = (a: string): string => (a === p0 ? p1 : p0)
  const gamma = options.gamma ?? 0.9
  const explore = options.explore ?? 0.2
  const decay = options.alphaDecay ?? 0.999
  const alphaMin = options.alphaMin ?? 0.01
  const strategy = (t: MinimaxQTables | undefined, agent: string, o: unknown): readonly number[] => {
    const m = n[agent] ?? 1
    return t?.pi[observationKey(o)] ?? new Array<number>(m).fill(1 / m)
  }
  /** The values of a family, over the agents a joint transition updates. */
  const updated = <T>(
    t: Transition<PerAgent<unknown>, PerAgent<number>>,
    f: (agent: string, key: string, own: Transition<unknown, number>, opponentAction: number) => T,
  ): Record<string, T> => {
    const out: Record<string, T> = {}
    for (const a of env.possibleAgents) {
      const own = agentTransition(t, a)
      const o = t.action[opponent(a)]
      if (own !== undefined && o !== undefined) out[a] = f(a, observationKey(own.observation), own, o)
    }
    return out
  }
  const byAgent = <T>(f: (agent: string, i: number) => T): Record<string, T> =>
    Object.fromEntries(env.possibleAgents.map((a, i) => [a, f(a, i)]))
  const target = (tab: MinimaxQTables, own: Transition<unknown, number>): number =>
    own.reward + (own.terminated ? 0 : gamma * (tab.V[observationKey(own.nextObservation)] ?? 0))
  const zeroTable = (agent: string): number[][] =>
    Array.from({ length: n[agent] ?? 1 }, () => new Array<number>(n[opponent(agent)] ?? 1).fill(0))
  return observableAgent<
    MinimaxQState,
    PerAgent<unknown>,
    PerAgent<number>,
    MinimaxQLearnChannels,
    MinimaxQActChannels
  >({
    name: 'minimaxQ',
    config: { gamma, explore, alphaDecay: decay } as Json,
    init: () => ({
      tables: Object.fromEntries(
        env.possibleAgents.map((a) => [a, { Q: {}, V: {}, pi: {}, alpha: options.alpha ?? 1 }]),
      ),
      steps: 0,
    }),
    channels: { learn: minimaxQLearnChannels, act: minimaxQActChannels },
    decide: (s, obs, k, step) => {
      const strategies = step('strategies', () => byAgent((a) => strategy(s.tables[a], a, obs[a])))
      const explored = step('explored', () =>
        byAgent((_a, i) => (uniform(foldIn(foldIn(k, i), 0), []).data[0] ?? 0) < explore),
      )
      return {
        action: step('action', () =>
          byAgent((a, i) => {
            const ki = foldIn(k, i)
            return explored()[a]
              ? randomIndex(foldIn(ki, 1), n[a] ?? 1)
              : sampleIndex(foldIn(ki, 2), strategies()[a] ?? [])
          }),
        ),
        channels: {
          'act/strategy/*': step('act/strategy/*', () => byAgent((a) => fromVector(strategies()[a] ?? []))),
          'act/value/*': step('act/value/*', () => byAgent((a) => s.tables[a]?.V[observationKey(obs[a])] ?? 0)),
          'act/explored/*': step('act/explored/*', () => byAgent((a) => Number(explored()[a]))),
        },
      }
    },
    report: (s, t, previous) => ({
      'learn/q/*': () => updated(t, (a, key) => tensor(s.tables[a]?.Q[key] ?? zeroTable(a))),
      'learn/value/*': () => updated(t, (a, key) => s.tables[a]?.V[key] ?? 0),
      'learn/strategy/*': () => updated(t, (a, key) => fromVector(s.tables[a]?.pi[key] ?? [])),
      'learn/td-error/*': () =>
        updated(t, (a, key, own, o) => {
          const before = previous.tables[a] as MinimaxQTables
          return target(before, own) - (before.Q[key]?.[own.action]?.[o] ?? 0)
        }),
      'learn/alpha/*': () => updated(t, (a) => s.tables[a]?.alpha ?? 0),
    }),
    greedy: (s, obs) =>
      Object.fromEntries(env.possibleAgents.map((a) => [a, argmaxOf(strategy(s.tables[a], a, obs[a]))])),
    learn: (s, t) => {
      const tables: Record<string, MinimaxQTables> = {}
      for (const a of env.possibleAgents) {
        const tab = s.tables[a] as MinimaxQTables
        const own = agentTransition(t, a)
        const o = t.action[opponent(a)]
        if (own === undefined || o === undefined) {
          tables[a] = tab
          continue
        }
        const key = observationKey(own.observation)
        const q = tab.Q[key] ?? zeroTable(a)
        const y = target(tab, own)
        const after = q.map((row, i) =>
          i === own.action ? row.map((v, j) => (j === o ? v + tab.alpha * (y - v) : v)) : row,
        )
        const solution = solveZeroSum(after)
        tables[a] = {
          Q: { ...tab.Q, [key]: after },
          V: { ...tab.V, [key]: solution.value },
          pi: { ...tab.pi, [key]: solution.row },
          alpha: Math.max(alphaMin, tab.alpha * decay),
        }
      }
      return { tables, steps: s.steps + 1 }
    },
  })
}

/**
 * The mixed strategy a minimax-Q agent has learned for an observation (uniform where it has not learned).
 *
 * @param state - The minimax-Q state.
 * @param agent - The agent.
 * @param observation - The observation.
 * @returns Action probabilities.
 * @concept multi-agent-learning
 * @example
 * ```ts
 * import { minimaxQ, minimaxQStrategy } from 'omai-engine/agents'
 * import { matrixGame } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = minimaxQ(matrixGame.create({ game: 'rockPaperScissors' }))
 * minimaxQStrategy(agent.init(key(0)), 'player_0', 0).length // => 0
 * ```
 */
export function minimaxQStrategy(state: MinimaxQState, agent: string, observation: unknown): readonly number[] {
  return state.tables[agent]?.pi[observationKey(observation)] ?? []
}

// --------------------------------------------------------------------------------------------------- self-play

/** Options of {@link selfPlayAlgorithm} and {@link selfPlay}. */
export interface SelfPlayOptions {
  /** The seat the learner trains in (default the first agent). */
  readonly seat?: string
  /** Swap between the first two seats each generation (default false), for games where one network plays both. */
  readonly alternateSeats?: boolean
  /** Environment steps of training per generation (default 1000). */
  readonly stepsPerGeneration?: number
  /** Snapshots kept as opponents (default 10). */
  readonly poolSize?: number
  /** Probability of facing the latest snapshot rather than a uniform draw from the pool (default 0.5). */
  readonly latestProbability?: number
  /** How snapshots play: their greedy policy (default) or their exploratory one. */
  readonly opponent?: 'greedy' | 'behaviour'
}

/** The state of {@link selfPlayAlgorithm}. */
export interface SelfPlayState<G> {
  readonly learner: G
  /** Frozen snapshots of the learner, oldest first. */
  readonly pool: readonly G[]
  readonly generation: number
  /** Mean training return of the last generation, and the pool index of its opponent. */
  readonly meanReturn: number
  readonly opponent: number
}

const isAec = <S, O, A>(env: AecEnv<S, O, A> | ParallelEnv<S, O, A>): env is AecEnv<S, O, A> => 'currentAgent' in env

/** What {@link selfPlayAlgorithm} writes. */
export interface SelfPlayChannels {
  readonly meanReturn: RealSteps
  readonly opponent: CountSteps
}

/**
 * The channels of {@link selfPlayAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { selfPlayChannels } from 'omai-engine/agents'
 * Object.keys(selfPlayChannels) // => ['meanReturn', 'opponent']
 * ```
 */
export const selfPlayChannels: ChannelTable<SelfPlayChannels> = {
  meanReturn: stepChannels.real('mean training return of the generation', 'higher'),
  opponent: stepChannels.integer('pool index of the generation opponent'),
}

/**
 * A learner's switched-on channels written into the run of the loop that trains it, at the learner's own step count
 * (`before` steps were taken earlier), and not into the run of one generation's training.
 */
function onRunOf<G, O, A>(
  recording: AgentRecording<G, O, A>,
  ctx: Pick<StepContext, 'run' | 'wants'>,
  before: number,
): AgentRecording<G, O, A> {
  // Training takes one decision and one learning step per environment step: the steps learnt say which one this is.
  let learnt = 0
  const here = (): Pick<LogContext, 'wants' | 'log'> => ({
    wants: (path) => ctx.wants(path),
    log: defaultLogContext(ctx.run, before + learnt + 1).log,
  })
  return {
    ...recording,
    act: (agent, state, observation, key) => recording.act(agent, state, observation, key, here()),
    learn: (agent, state, transition, key) => {
      const next = recording.learn(agent, state, transition, key, here())
      learnt += 1
      return next
    },
  }
}

/**
 * Self-play against a pool of past selves (as in fictitious-play-style league training): each generation picks an
 * opponent snapshot (the latest with probability `latestProbability`, otherwise uniformly from the pool), trains the
 * single-agent learner for `stepsPerGeneration` steps in the one-seat view of the game with every other seat played
 * by that snapshot (`aecSingleAgentView` for turn-based games, `singleAgentView` for simultaneous ones), and then
 * adds the learner to the pool. Records the mean training return per generation. The typed channels an observable
 * learner has switched on are written into this run at the learner's own step count, 1 to
 * `generations * stepsPerGeneration`; the decisions of the frozen opponents are not.
 *
 * @param env - The game (turn-based or simultaneous).
 * @param learner - A single-agent learner for the seat's observations and actions (DQN, tabular, ...).
 * @param options - Seats, steps per generation and the snapshot pool.
 * @returns The algorithm.
 * @concept self-play
 * @index algorithm Self-play against a pool of past selves.
 * @example
 * ```ts
 * import { dqn, selfPlayAlgorithm } from 'omai-engine/agents'
 * import { nim } from 'omai-engine/environments'
 * const env = nim.create({ heaps: [1, 2] })
 * const spaces = { observationSpace: env.observationSpaces['player_0'], actionSpace: env.actionSpaces['player_0'] }
 * selfPlayAlgorithm(env, dqn(spaces, { hidden: [8] })).name // => 'selfPlay:dqn'
 * ```
 */
export function selfPlayAlgorithm<G, S, O, A>(
  env: AecEnv<S, O, A> | ParallelEnv<S, O, A>,
  learner: Agent<G, O, A>,
  options: SelfPlayOptions = {},
): Algorithm<SelfPlayState<G>, keyof SelfPlayChannels> {
  const first = options.seat ?? env.possibleAgents[0] ?? 'player_0'
  const seats = options.alternateSeats === true ? env.possibleAgents.slice(0, 2) : [first]
  const steps = options.stepsPerGeneration ?? 1000
  const poolSize = options.poolSize ?? 10
  const latest = options.latestProbability ?? 0.5
  const policyOf = (g: G): Policy<O, A> =>
    options.opponent === 'behaviour' ? behaviourPolicy(learner, g) : greedyPolicyOf(learner, g)
  const viewFor = (seat: string, opponent: G): Env<unknown, O, A> => {
    const others = Object.fromEntries(env.possibleAgents.filter((a) => a !== seat).map((a) => [a, policyOf(opponent)]))
    return (isAec(env) ? aecSingleAgentView(env, seat, others) : singleAgentView(env, seat, others)) as Env<
      unknown,
      O,
      A
    >
  }
  const { recording } = learner
  const schema = channels({
    metrics: {
      meanReturn: { description: selfPlayChannels.meanReturn.description, direction: 'higher' },
      opponent: { description: selfPlayChannels.opponent.description },
    },
  })
  return {
    name: `selfPlay:${learner.name}`,
    config: { env: env.spec.id, learner: learner.config, stepsPerGeneration: steps, poolSize, latest } as Json,
    schema: recording === undefined ? schema : withContract(schema, recording.sources),
    // A game may give -Infinity for a forbidden move or a loss; only a mean that is not a number is a lost generation.
    done: (s) => (Number.isNaN(s.meanReturn) ? 'diverged' : undefined),
    reason: (_s, _t, status) => (status === 'diverged' ? 'the mean return of a generation is not a number' : undefined),
    init: (k) => {
      const g = learner.init(foldIn(k, 0))
      return { learner: g, pool: [g], generation: 0, meanReturn: 0, opponent: 0 }
    },
    step: (s, ctx) => {
      const u = uniform(foldIn(ctx.key, 0), [2]).data
      const index =
        (u[0] ?? 0) < latest ? s.pool.length - 1 : Math.min(s.pool.length - 1, Math.floor((u[1] ?? 0) * s.pool.length))
      const seat = seats[s.generation % seats.length] ?? first
      const opponent = s.pool[index] as G
      const current = s.learner
      const seated: Agent<G, O, A> = {
        ...learner,
        init: () => current,
        ...(recording === undefined ? {} : { recording: onRunOf(recording, ctx, s.generation * steps) }),
      }
      const trained = trainAgent(viewFor(seat, opponent), seated, {
        maxSteps: steps,
        key: foldIn(ctx.key, 1),
        checkpoints: false,
        parent: ctx.run,
      })
      return {
        learner: trained.agent,
        pool: [...s.pool, trained.agent].slice(-poolSize),
        generation: s.generation + 1,
        // A generation whose training left the finite numbers has no mean return, whatever episodes it finished.
        meanReturn:
          trained.status === 'diverged' ? Number.NaN : trained.returns.length === 0 ? 0 : meanOf(trained.returns),
        opponent: index,
      }
    },
    // Before the first generation nothing has been played.
    observe: (s): ObservationOf<SelfPlayChannels> => ({
      metrics: s.generation === 0 ? {} : { meanReturn: s.meanReturn, opponent: s.opponent },
    }),
  }
}

/** The result of {@link selfPlay}. */
export interface SelfPlayResult<G> {
  readonly learner: G
  readonly pool: readonly G[]
  readonly state: SelfPlayState<G>
  readonly runId: string
}

/**
 * Train a learner by self-play against snapshots of itself (see {@link selfPlayAlgorithm}). For an
 * {@link ObservableAgent} the result has `observed`: the channels switched on, a series each over all the generations.
 *
 * @param env - The game.
 * @param learner - The single-agent learner.
 * @param options - Self-play options, `generations` (default 10) and run options.
 * @returns The trained learner state and the snapshot pool.
 * @concept self-play
 * @example
 * ```ts
 * import { selfPlay } from 'omai-engine/agents'
 * import { matrixGame } from 'omai-engine/environments'
 * import { policyAgent } from 'omai-engine/rl'
 * selfPlay(matrixGame.create({ rounds: 5 }), policyAgent(() => 1), { generations: 2, stepsPerGeneration: 5 }).state.meanReturn // => 5
 * ```
 */
export function selfPlay<G, S, O, A, L, Q, LC, QC>(
  env: AecEnv<S, O, A> | ParallelEnv<S, O, A>,
  learner: ObservableAgent<G, O, A, L, Q, LC, QC>,
  options?: SelfPlayOptions & { readonly generations?: number } & Partial<Omit<RunOptions, 'maxSteps'>>,
): SelfPlayResult<G> & { readonly observed: AgentObserved<L, Q, LC, QC> }
export function selfPlay<G, S, O, A>(
  env: AecEnv<S, O, A> | ParallelEnv<S, O, A>,
  learner: Agent<G, O, A>,
  options?: SelfPlayOptions & { readonly generations?: number } & Partial<Omit<RunOptions, 'maxSteps'>>,
): SelfPlayResult<G>
export function selfPlay<G, S, O, A>(
  env: AecEnv<S, O, A> | ParallelEnv<S, O, A>,
  learner: Agent<G, O, A>,
  options: SelfPlayOptions & { readonly generations?: number } & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): SelfPlayResult<G> & { readonly observed?: Readonly<Record<string, unknown>> } {
  const {
    generations,
    seed: _seed,
    key: _key,
    tracer: _tracer,
    policy: _policy,
    runId: _runId,
    parent: _parent,
    start: _s,
    ...rest
  } = options
  const algorithm = selfPlayAlgorithm(env, learner, rest)
  const settings = { ...runOptions(options), maxSteps: generations ?? 10 }
  const { recording } = learner
  const result =
    recording === undefined
      ? { ...runAlgorithm(algorithm, settings), observed: {} }
      : recordedRun(algorithm, recording.table, recording.logs, settings)
  return {
    // An observable agent with nothing switched on has an empty record of it, as its type says.
    ...('withObservables' in learner ? { observed: result.observed } : {}),
    learner: result.state.learner,
    pool: result.state.pool,
    state: result.state,
    runId: result.runId,
  }
}

// ---------------------------------------------------------------------------------------- fictitious self-play

/** Options of {@link fictitiousSelfPlayAlgorithm}. */
export interface FictitiousSelfPlayOptions extends DqnOptions {
  /** Anticipatory parameter: probability of playing the best response in an episode (default 0.1). */
  readonly eta?: number
  /** Hidden widths of the average-policy network (default `[64]`), its learning rate (default 1e-3). */
  readonly averageHidden?: readonly number[]
  readonly averageLearningRate?: number
  /** Reservoir of the best response's (observation, action) pairs (default 2000), batch and updates per episode. */
  readonly reservoirSize?: number
  readonly averageBatchSize?: number
  readonly averageUpdates?: number
  /**
   * The channels of each player's best response to record, as `dqn(...).withObservables` takes them (default none).
   * They are written under the player's name (`player_0/learn/loss`), at the player's own learning step; there is an
   * `act/...` value only for the decisions the best response made, not those of the average policy.
   */
  readonly observe?: {
    readonly learn?: ChannelChoices<DqnLearnChannels>
    readonly act?: ChannelChoices<DqnActChannels>
  }
}

/** The channels of each player's best response, by player: those switched on (`LC` and `QC`), a series each. */
export type PlayersObserved<LC, QC> = Readonly<Record<string, AgentObserved<DqnLearnChannels, DqnActChannels, LC, QC>>>

/** Entries of one player, under the player's name. */
const underPlayers = <T>(players: readonly string[], entries: Readonly<Record<string, T>>): Record<string, T> =>
  Object.fromEntries(
    players.flatMap((p) => Object.entries(entries).map(([name, entry]) => [`${p}/${name}`, entry] as const)),
  )

/** A log context whose paths are those of one player, writing at one of the player's steps. */
function playersLog(ctx: StepContext, player: string, step: number): Pick<LogContext, 'wants' | 'log'> {
  const at = defaultLogContext(ctx.run, step)
  return {
    wants: (path) => ctx.wants(`${player}/${path}`),
    log: (path, value) => at.log(`${player}/${path}`, value),
  }
}

/** One player's state in neural fictitious self-play. */
export interface FspPlayer {
  readonly br: DqnState
  readonly average: ParamTree
  readonly averageOpt: unknown
  readonly reservoir: Reservoir<{ readonly observation: readonly number[]; readonly action: number }>
  readonly averageLoss: number
  /** The gradient norm of the average policy's last minibatch. */
  readonly averageGradientNorm: number
}

/** The state of {@link fictitiousSelfPlayAlgorithm}. */
export interface FspState {
  readonly players: PerAgent<FspPlayer>
  readonly episodes: number
  /** The returns of the last episode. */
  readonly returns: PerAgent<number>
}

interface FspModel {
  readonly best: Agent<DqnState, readonly number[], number>
  readonly averageApply: (p: ParamTree, x: Value) => Value
  readonly averageParams: ParamTree
  readonly size: number
  readonly nActions: number
}

function fspModel<S>(env: AecEnv<S, readonly number[], number>, options: FictitiousSelfPlayOptions): FspModel {
  const first = env.possibleAgents[0] ?? 'player_0'
  const observationSpace = env.observationSpaces[first] as Space
  const actionSpace = env.actionSpaces[first] as Space
  const size = encodedSize(observationSpace)
  const nActions = actionCount(actionSpace, 'fictitiousSelfPlay')
  const net = mlp([size, ...(options.averageHidden ?? [64]), nActions], {
    key: foldIn(resolveKey(options, 'fspModel'), 77),
  })
  // The best response is a DQN over the options DQN takes; the rest are the average policy's and the schedule's.
  const {
    eta: _eta,
    averageHidden: _averageHidden,
    averageLearningRate: _averageLearningRate,
    reservoirSize: _reservoirSize,
    averageBatchSize: _averageBatchSize,
    averageUpdates: _averageUpdates,
    observe: _observe,
    ...dqnOptions
  } = options
  const best = dqn({ observationSpace, actionSpace }, dqnOptions)
  return {
    best: options.observe === undefined ? best : best.withObservables(options.observe),
    averageApply: (p, x) => net.apply(p as typeof net.params, x),
    averageParams: net.params,
    size,
    nActions,
  }
}

/** The average policy's action probabilities, restricted to the legal actions when given. */
function averageProbabilities(
  model: FspModel,
  params: ParamTree,
  observation: readonly number[],
  legal?: readonly number[],
): number[] {
  const logits = toFlat(model.averageApply(params, rowsTensor([observation], model.size)))
  const allowed = legal ?? Array.from({ length: model.nActions }, (_, a) => a)
  const p = toFlat(
    softmax(fromStorage(Float64Array.from(allowed.map((a) => logits[a] ?? 0)), [allowed.length], 'float64'), -1),
  )
  const out = new Array<number>(model.nActions).fill(0)
  for (const [i, a] of allowed.entries()) out[a] = p[i] ?? 0
  return out
}

/** What {@link fictitiousSelfPlayAlgorithm} writes. */
export interface FictitiousSelfPlayChannels {
  readonly averageLoss: RealSteps
  readonly gradientNorm: RealSteps
  readonly firstPlayerReturn: RealSteps
}

/**
 * The channels of {@link fictitiousSelfPlayAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fictitiousSelfPlayChannels } from 'omai-engine/agents'
 * Object.keys(fictitiousSelfPlayChannels) // => ['averageLoss', 'gradientNorm', 'firstPlayerReturn']
 * ```
 */
export const fictitiousSelfPlayChannels: ChannelTable<FictitiousSelfPlayChannels> = {
  averageLoss: stepChannels.real('cross-entropy of the average policy on the reservoir', 'lower'),
  gradientNorm: stepChannels.real('global norm of the gradient of the last minibatch', 'lower'),
  firstPlayerReturn: stepChannels.real('return of player_0 in the episode'),
}

/**
 * Neural fictitious self-play (Heinrich and Silver 2016; fictitious self-play, Heinrich, Lanctot and Silver 2015)
 * for turn-based games, as an {@link Algorithm} over episodes. Every player has a best-response learner (DQN on the
 * transitions between its own turns) and an average-policy network trained by supervised learning (cross-entropy) on
 * a reservoir of its best response's own actions, so it tracks the average of past best responses: fictitious play
 * in sample-based form. In each episode a player plays its best response (epsilon-greedy) with the anticipatory
 * probability `eta` and its average policy otherwise; the average policy approaches a Nash equilibrium in two-player
 * zero-sum games. Records the players' returns and average-policy losses, and the channels of the best responses
 * named in `options.observe`.
 *
 * @param env - A turn-based game with number-array observations (Kuhn and Leduc poker's information states).
 * @param options - DQN options for the best responses, `eta`, and the average network and reservoir.
 * @returns The algorithm.
 * @concept fictitious-play
 * @index algorithm Neural fictitious self-play.
 * @example
 * ```ts
 * import { fictitiousSelfPlayAlgorithm } from 'omai-engine/agents'
 * import { kuhnPoker } from 'omai-engine/environments'
 * fictitiousSelfPlayAlgorithm(kuhnPoker.create(), { hidden: [16] }).name // => 'fictitiousSelfPlay'
 * ```
 */
export function fictitiousSelfPlayAlgorithm<S>(
  env: AecEnv<S, readonly number[], number>,
  options: FictitiousSelfPlayOptions = {},
): Algorithm<FspState, keyof FictitiousSelfPlayChannels> {
  const model = fspModel(env, options)
  const eta = options.eta ?? 0.1
  const opt = adam({ learningRate: options.averageLearningRate ?? 1e-3 })
  const capacity = options.reservoirSize ?? 2000
  const batch = options.averageBatchSize ?? 64
  const updates = options.averageUpdates ?? 1
  const agents = env.possibleAgents
  const pending = (): Record<
    string,
    { observation: readonly number[]; action: number; reward: number } | undefined
  > => ({})
  const { recording } = model.best
  const schema = channels({
    metrics: {
      averageLoss: {
        description: fictitiousSelfPlayChannels.averageLoss.description,
        direction: 'lower',
        quantity: 'objective',
      },
      gradientNorm: gradientNormMetric,
      firstPlayerReturn: { description: fictitiousSelfPlayChannels.firstPlayerReturn.description },
    },
  })
  return {
    name: 'fictitiousSelfPlay',
    config: { env: env.spec.id, eta, reservoirSize: capacity, averageBatchSize: batch } as Json,
    schema: recording === undefined ? schema : withContract(schema, underPlayers(agents, recording.sources)),
    init: (k) => ({
      players: Object.fromEntries(
        agents.map((a, i) => [
          a,
          {
            br: model.best.init(foldIn(k, i)),
            average: model.averageParams,
            averageOpt: opt.init(model.averageParams),
            reservoir: reservoir(capacity),
            averageLoss: 0,
            averageGradientNorm: 0,
          },
        ]),
      ),
      episodes: 0,
      returns: {},
    }),
    step: (s, ctx) => {
      const players: Record<string, FspPlayer> = { ...s.players } as Record<string, FspPlayer>
      const modes = Object.fromEntries(
        agents.map((a, i) => [a, (uniform(foldIn(foldIn(ctx.key, 0), i), []).data[0] ?? 0) < eta ? 'best' : 'average']),
      )
      const last = pending()
      const returns: Record<string, number> = Object.fromEntries(agents.map((a) => [a, 0]))
      let state = env.reset(foldIn(ctx.key, 1))
      const learnFrom = (a: string, next: readonly number[], terminated: boolean, k: Key): void => {
        const p = last[a]
        const pl = players[a]
        if (p === undefined || pl === undefined) return
        const t: Transition<readonly number[], number> = {
          observation: p.observation,
          action: p.action,
          reward: p.reward,
          nextObservation: next,
          terminated,
          truncated: false,
        }
        const br = learnAndRecord(model.best, pl.br, t, k, playersLog(ctx, a, pl.br.steps + 1))
        players[a] = { ...pl, br }
        last[a] = undefined
      }
      for (let t = 0; t < 10_000; t++) {
        const mover = env.currentAgent(state)
        if (mover === undefined) break
        const kt = foldIn(foldIn(ctx.key, 2), t)
        const observation = encodeObservation(env.observationSpaces[mover], env.observe(state, mover))
        learnFrom(mover, observation, false, foldIn(kt, 0))
        const pl = players[mover] as FspPlayer
        let action: number
        if (modes[mover] === 'best') {
          // The step that will learn from this decision is the player's next.
          const log = playersLog(ctx, mover, pl.br.steps + 1)
          action = actAndRecord(model.best, pl.br, observation, foldIn(kt, 1), log)
          players[mover] = { ...pl, reservoir: reservoirAdd(pl.reservoir, { observation, action }, foldIn(kt, 2)) }
        } else {
          const legal = env.legalActions?.(state, mover)
          action = sampleIndex(foldIn(kt, 3), averageProbabilities(model, pl.average, observation, legal))
        }
        const r = env.step(state, action, foldIn(kt, 4))
        for (const [a, x] of Object.entries(r.rewards)) {
          returns[a] = (returns[a] ?? 0) + x
          const p = last[a]
          if (p !== undefined) last[a] = { ...p, reward: p.reward + x }
        }
        last[mover] = { observation, action, reward: r.rewards[mover] ?? 0 }
        state = r.state
      }
      for (const [i, a] of agents.entries()) {
        learnFrom(
          a,
          encodeObservation(env.observationSpaces[a], env.observe(state, a)),
          true,
          foldIn(foldIn(ctx.key, 3), i),
        )
        let pl = players[a] as FspPlayer
        for (let u = 0; u < updates && pl.reservoir.size > 0; u++) {
          const items = reservoirDraws(
            pl.reservoir,
            foldIn(foldIn(foldIn(ctx.key, 4), i), u),
            Math.min(batch, pl.reservoir.size),
          )
          const x = rowsTensor(
            items.map((it) => it.observation),
            model.size,
          )
          const y = fromStorage(Float64Array.from(items.map((it) => it.action)), [items.length], 'float64')
          const step = gradientStep((p) => crossEntropy(model.averageApply(p, x), y), pl.average, opt, pl.averageOpt)
          pl = {
            ...pl,
            average: step.params,
            averageOpt: step.optState,
            averageLoss: step.loss,
            averageGradientNorm: step.gradientNorm,
          }
        }
        players[a] = pl
      }
      return { players, episodes: s.episodes + 1, returns }
    },
    done: (s) =>
      divergedIfNotFinite(
        ...agents.map((a) => s.players[a]?.averageLoss ?? 0),
        ...agents.map((a) => s.players[a]?.averageGradientNorm ?? 0),
        ...Object.values(s.returns),
      ),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'a loss, a gradient norm or a return is not finite' : undefined,
    // Before the first episode nothing has been played or trained.
    observe: (s): ObservationOf<FictitiousSelfPlayChannels> => ({
      metrics:
        s.episodes === 0
          ? {}
          : {
              averageLoss: meanOf(agents.map((a) => s.players[a]?.averageLoss ?? 0)),
              gradientNorm: meanOf(agents.map((a) => s.players[a]?.averageGradientNorm ?? 0)),
              firstPlayerReturn: s.returns[agents[0] ?? 'player_0'] ?? 0,
            },
    }),
  }
}

/** The result of {@link fictitiousSelfPlay}. */
export interface FictitiousSelfPlayResult {
  readonly state: FspState
  /** The average policy of an agent as action probabilities (restricted to legal actions when given). */
  averagePolicy(agent: string, observation: readonly number[], legal?: readonly number[]): number[]
  /** The average policy of an agent as a sampling policy. */
  policy(agent: string): Policy<readonly number[], number>
  readonly runId: string
}

/**
 * Train by neural fictitious self-play (see {@link fictitiousSelfPlayAlgorithm}) for a number of episodes; the
 * result exposes each player's average policy, the strategy that approaches equilibrium. With `observe` it also has
 * `observed`: the chosen channels of each player's best response.
 *
 * @param env - The turn-based game.
 * @param options - Algorithm options, `episodes` (default 1000) and run options.
 * @returns The final state and the average policies.
 * @concept fictitious-play
 * @example
 * ```ts
 * import { fictitiousSelfPlay } from 'omai-engine/agents'
 * import { kuhnPoker } from 'omai-engine/environments'
 * const r = fictitiousSelfPlay(kuhnPoker.create(), { hidden: [8], averageHidden: [8], episodes: 3 })
 * r.averagePolicy('player_0', [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]).length // => 2
 * ```
 */
export function fictitiousSelfPlay<
  S,
  const U extends ChannelChoices<DqnLearnChannels> = NoAgentChannels,
  const W extends ChannelChoices<DqnActChannels> = NoAgentChannels,
>(
  env: AecEnv<S, readonly number[], number>,
  options: FictitiousSelfPlayOptions & { readonly episodes?: number } & Partial<Omit<RunOptions, 'maxSteps'>> & {
      readonly observe: {
        readonly learn?: WrittenChoices<U, DqnLearnChannels>
        readonly act?: WrittenChoices<W, DqnActChannels>
      }
    },
): FictitiousSelfPlayResult & { readonly observed: PlayersObserved<U, W> }
export function fictitiousSelfPlay<S>(
  env: AecEnv<S, readonly number[], number>,
  options?: FictitiousSelfPlayOptions & { readonly episodes?: number } & Partial<Omit<RunOptions, 'maxSteps'>>,
): FictitiousSelfPlayResult
export function fictitiousSelfPlay<S>(
  env: AecEnv<S, readonly number[], number>,
  options: FictitiousSelfPlayOptions & { readonly episodes?: number } & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): FictitiousSelfPlayResult & { readonly observed?: Readonly<Record<string, Readonly<Record<string, unknown>>>> } {
  const {
    episodes,
    seed: _seed,
    key: _key,
    tracer: _tracer,
    policy: _policy,
    runId: _runId,
    parent: _parent,
    start: _s,
    ...rest
  } = options
  const model = fspModel(env, rest)
  const algorithm = fictitiousSelfPlayAlgorithm(env, rest)
  const settings = { ...runOptions(options), maxSteps: episodes ?? 1000 }
  const { recording } = model.best
  const players = env.possibleAgents
  const result =
    recording === undefined
      ? { ...runAlgorithm(algorithm, settings), observed: {} }
      : recordedRun(algorithm, underPlayers(players, recording.table), underPlayers(players, recording.logs), settings)
  const written: Readonly<Record<string, unknown>> = result.observed
  // Each player's channels under their own names, each still read from the tape when first asked for.
  const ofPlayer = (player: string): Readonly<Record<string, unknown>> =>
    Object.defineProperties(
      {},
      Object.fromEntries(
        Object.keys(recording?.logs ?? {}).map((name) => [
          name,
          { enumerable: true, get: () => written[`${player}/${name}`] },
        ]),
      ),
    )
  const params = (agent: string): ParamTree => {
    const p = result.state.players[agent]
    if (p === undefined) throw new OmaiError('value', `fictitiousSelfPlay: no agent ${agent}`)
    return p.average
  }
  return {
    ...(rest.observe === undefined ? {} : { observed: Object.fromEntries(players.map((p) => [p, ofPlayer(p)])) }),
    state: result.state,
    averagePolicy: (agent, observation, legal) => averageProbabilities(model, params(agent), observation, legal),
    policy: (agent) => (o, k) => sampleIndex(k, averageProbabilities(model, params(agent), o)),
    runId: result.runId,
  }
}
