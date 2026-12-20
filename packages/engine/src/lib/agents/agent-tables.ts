/**
 * The agents as option tables, by family, like the bandit strategies: each entry has a space of its knobs (the step
 * size, the discount and exploration of a tabular agent; the width and depth of the networks and the learning rate of a
 * deep one; the planner's discount and budget), properties that say what it needs of an environment (its action space,
 * discrete observations, a model), and builds the agent over an environment made. `agentTable` holds them all, and
 * `agentMethod` runs any of them on any environment of the registry as a method of the agent base.
 *
 * @index table Agent tables by family, with spaces of their knobs, and agentMethod.
 */

import { OmaiError, range } from '../base/index.ts'
import { checkOptions, estimatorOptions } from '../estimator/options.ts'
import type { Key } from '../random/index.ts'
import type { Agent, Env } from '../rl/index.ts'
import {
  completeOption,
  contains,
  type DictSpace,
  dict,
  int,
  type Knobs,
  type ModeConfig,
  type Option,
  type OptionTable,
  optionTable,
  readKnobs,
  real,
  type Space,
  type SpaceValue,
  type UnionSpace,
} from '../space/index.ts'
import { ddpg, sac, sacDiscrete, td3 } from './actor-critic.ts'
import { type AgentMethod, type AgentMethodChoices, defineAgentMethod, type GridLayout } from './agent-base.ts'
import { c51, iqn, qrDqn, rainbow } from './distributional.ts'
import { mctsAgent, policyIterationAgent, sweepingPlannerAgent, valueIterationAgent } from './planning.ts'
import { a2c, ppo, reinforce, trpo } from './policy-gradient.ts'
import {
  doubleQLearning,
  dynaQ,
  expectedSarsa,
  monteCarloControl,
  nStepSarsa,
  prioritizedSweeping,
  qLearning,
  sarsa,
  sarsaLambda,
} from './tabular.ts'
import { dqn } from './value-based.ts'

/** An agent over any environment: its state, observations and actions are its own business. */
export type AnyAgent = Agent<unknown, unknown, unknown>

/** What an entry of an agent table builds: the agent over an environment made, its networks from the key. */
export type AgentBuilder = (env: Env<unknown, unknown, unknown>, key: Key) => AnyAgent

/** What an agent needs of an environment, and the family it belongs to. */
export interface AgentProperties {
  readonly family: 'tabular' | 'value-based' | 'policy-gradient' | 'actor-critic' | 'planner'
  /** The action spaces it acts in. */
  readonly actions: 'discrete' | 'continuous' | 'both'
  /** Whether it needs discrete observations (a table of states). */
  readonly discreteObservations: boolean
  /** Whether it needs the environment's tabular model (`env.model`). */
  readonly model: boolean
}

// An agent of one of the factories, as the tables hold it.
const held = <G, O, A>(agent: Agent<G, O, A>): AnyAgent => agent as unknown as AnyAgent

// The knobs every family shares.
const discount = (value = 0.99): ReturnType<typeof real> => real(0, 1, { default: value, label: 'discount gamma' })
const stepSize = (value = 0.1): ReturnType<typeof real> => real(0.01, 1, { default: value, label: 'step size alpha' })
const exploration = (): ReturnType<typeof real> => real(0, 1, { default: 0.1, label: 'exploration epsilon' })
const learningRate = (value: number): ReturnType<typeof real> =>
  real(1e-5, 0.1, { default: value, log: true, label: 'learning rate' })
const width = (): ReturnType<typeof int> => int(4, 256, { default: 64, label: 'units per hidden layer' })
const depth = (value: number): ReturnType<typeof int> => int(1, 3, { default: value, label: 'hidden layers' })

// The hidden widths of a network from its knobs.
const hiddenOf = (k: Knobs): number[] => range(k('depth')).map(() => k('width'))

// --------------------------------------------------------------------------------------------------------- tabular

const tabularKnobs = { alpha: stepSize(), gamma: discount(), epsilon: exploration() }
const tabularProperties: AgentProperties = {
  family: 'tabular',
  actions: 'discrete',
  discreteObservations: true,
  model: false,
}
const tabularOptions = (k: Knobs): { alpha: number; gamma: number; epsilon: number } => ({
  alpha: k('alpha'),
  gamma: k('gamma'),
  epsilon: k('epsilon'),
})

/**
 * The tabular control agents: Q-learning and its relatives over a table of action values, with their step size,
 * discount and exploration (and the knobs of their own: `n`, `lambda`, planning steps).
 *
 * @index table Tabular control agents with their knobs.
 * @example
 * ```ts
 * import { tabularAgents } from 'omai-engine/agents'
 * tabularAgents.names.slice(0, 3) // => ['q-learning', 'sarsa', 'expected-sarsa']
 * ```
 */
export const tabularAgents: OptionTable<AgentBuilder, AgentProperties> = optionTable<AgentBuilder, AgentProperties>(
  {
    'q-learning': {
      description: 'off-policy TD control towards the greedy action value',
      properties: tabularProperties,
      space: dict(tabularKnobs),
      make: (config) => (env) => held(qLearning(env, tabularOptions(readKnobs(dict(tabularKnobs), config)))),
    },
    sarsa: {
      description: 'on-policy TD control towards the value of the action taken next',
      properties: tabularProperties,
      space: dict(tabularKnobs),
      make: (config) => (env) => held(sarsa(env, tabularOptions(readKnobs(dict(tabularKnobs), config)))),
    },
    'expected-sarsa': {
      description: 'TD control towards the expected value under the policy',
      properties: tabularProperties,
      space: dict(tabularKnobs),
      make: (config) => (env) => held(expectedSarsa(env, tabularOptions(readKnobs(dict(tabularKnobs), config)))),
    },
    'n-step-sarsa': {
      description: 'Sarsa towards n-step returns',
      properties: tabularProperties,
      space: dict({ ...tabularKnobs, n: int(1, 16, { default: 3, label: 'steps n' }) }),
      make: (config) => (env) => {
        const k = readKnobs(dict({ ...tabularKnobs, n: int(1, 16, { default: 3 }) }), config)
        return held(nStepSarsa(env, { ...tabularOptions(k), n: k('n') }))
      },
    },
    'monte-carlo-control': {
      description: 'control from the returns of whole episodes',
      properties: tabularProperties,
      space: dict(tabularKnobs),
      make: (config) => (env) => held(monteCarloControl(env, tabularOptions(readKnobs(dict(tabularKnobs), config)))),
    },
    'sarsa-lambda': {
      description: 'Sarsa with eligibility traces',
      properties: tabularProperties,
      space: dict({ ...tabularKnobs, lambda: real(0, 1, { default: 0.9, label: 'trace decay lambda' }) }),
      make: (config) => (env) => {
        const k = readKnobs(dict({ ...tabularKnobs, lambda: real(0, 1, { default: 0.9 }) }), config)
        return held(sarsaLambda(env, { ...tabularOptions(k), lambda: k('lambda') }))
      },
    },
    'double-q-learning': {
      description: 'Q-learning with two tables, one choosing and one valuing the next action',
      properties: tabularProperties,
      space: dict(tabularKnobs),
      make: (config) => (env) => held(doubleQLearning(env, tabularOptions(readKnobs(dict(tabularKnobs), config)))),
    },
    'dyna-q': {
      description: 'Q-learning with planning steps on a learned model',
      properties: tabularProperties,
      space: dict({ ...tabularKnobs, planningSteps: int(0, 100, { default: 10, label: 'planning steps' }) }),
      make: (config) => (env) => {
        const k = readKnobs(dict({ ...tabularKnobs, planningSteps: int(0, 100, { default: 10 }) }), config)
        return held(dynaQ(env, { ...tabularOptions(k), planningSteps: k('planningSteps') }))
      },
    },
    'prioritized-sweeping': {
      description: 'planning on a learned model, the largest changes first',
      properties: tabularProperties,
      space: dict({ ...tabularKnobs, planningSteps: int(0, 100, { default: 10, label: 'planning steps' }) }),
      make: (config) => (env) => {
        const k = readKnobs(dict({ ...tabularKnobs, planningSteps: int(0, 100, { default: 10 }) }), config)
        return held(prioritizedSweeping(env, { ...tabularOptions(k), planningSteps: k('planningSteps') }))
      },
    },
  },
  { tag: 'agent', default: 'q-learning', label: 'tabular agent', description: 'A tabular control agent.' },
)

// ------------------------------------------------------------------------------------------------------- deep agents

// The knobs of a deep agent: its networks and its learning rate, and the discount (and an on-policy agent's rollout).
const deepKnobs = (lr: number, layers: number, rollout: number | undefined): DictSpace =>
  dict({
    width: width(),
    depth: depth(layers),
    learningRate: learningRate(lr),
    gamma: discount(),
    ...(rollout === undefined
      ? {}
      : { nSteps: int(1, 4096, { default: rollout, log: true, label: 'steps per rollout' }) }),
  })
interface DeepOptions {
  readonly hidden: number[]
  readonly learningRate: number
  readonly gamma: number
  readonly key: Key
  readonly nSteps?: number
}
const deepOptions = (space: DictSpace, config: ModeConfig, key: Key): DeepOptions => {
  const k = readKnobs(space, config)
  const rollout = 'nSteps' in space.spaces ? { nSteps: k('nSteps') } : {}
  return { hidden: hiddenOf(k), learningRate: k('learningRate'), gamma: k('gamma'), key, ...rollout }
}
// A deep entry: its knobs at the factory's defaults, and the factory over them.
const deep = (
  description: string,
  properties: AgentProperties,
  defaults: { readonly learningRate: number; readonly layers: number; readonly nSteps?: number },
  build: (env: Env<unknown, unknown, unknown>, options: DeepOptions) => AnyAgent,
): Option<AgentBuilder, AgentProperties> => {
  const space = deepKnobs(defaults.learningRate, defaults.layers, defaults.nSteps)
  return {
    description,
    properties,
    space,
    make: (config) => (env, key) => build(env, deepOptions(space, config, key)),
  }
}

const valueBased: AgentProperties = {
  family: 'value-based',
  actions: 'discrete',
  discreteObservations: false,
  model: false,
}

/**
 * The deep value-based agents: DQN and its distributional relatives, with the width and depth of their networks, the
 * learning rate and the discount.
 *
 * @index table Deep value-based agents with their knobs.
 * @example
 * ```ts
 * import { valueBasedAgents } from 'omai-engine/agents'
 * valueBasedAgents.names // => ['dqn', 'c51', 'qr-dqn', 'iqn', 'rainbow']
 * ```
 */
export const valueBasedAgents: OptionTable<AgentBuilder, AgentProperties> = optionTable<AgentBuilder, AgentProperties>(
  {
    dqn: deep(
      'deep Q-learning with a replay buffer and a target network',
      valueBased,
      { learningRate: 1e-3, layers: 2 },
      (env, o) => held(dqn(env, o)),
    ),
    c51: deep(
      'a categorical distribution of returns over fixed atoms',
      valueBased,
      { learningRate: 1e-3, layers: 2 },
      (env, o) => held(c51(env, o)),
    ),
    'qr-dqn': deep('quantiles of the return distribution', valueBased, { learningRate: 1e-3, layers: 1 }, (env, o) =>
      held(qrDqn(env, o)),
    ),
    iqn: deep(
      'implicit quantiles of the return distribution',
      valueBased,
      { learningRate: 1e-3, layers: 1 },
      (env, o) => held(iqn(env, o)),
    ),
    rainbow: deep(
      'C51 with double Q, duelling, noisy nets, n-step returns and priorities',
      valueBased,
      { learningRate: 1e-3, layers: 2 },
      (env, o) => held(rainbow(env, o)),
    ),
  },
  { tag: 'agent', default: 'dqn', label: 'value-based agent', description: 'A deep value-based agent.' },
)

const onPolicy: AgentProperties = {
  family: 'policy-gradient',
  actions: 'both',
  discreteObservations: false,
  model: false,
}

/**
 * The policy-gradient agents: REINFORCE, A2C, TRPO and PPO, with the width and depth of their networks, the learning
 * rate and the discount.
 *
 * @index table Policy-gradient agents with their knobs.
 * @example
 * ```ts
 * import { policyGradientAgents } from 'omai-engine/agents'
 * policyGradientAgents.names // => ['reinforce', 'a2c', 'trpo', 'ppo']
 * ```
 */
export const policyGradientAgents: OptionTable<AgentBuilder, AgentProperties> = optionTable<
  AgentBuilder,
  AgentProperties
>(
  {
    reinforce: deep(
      'Monte Carlo policy gradient with a baseline',
      onPolicy,
      { learningRate: 5e-3, layers: 2 },
      (env, o) => held(reinforce(env, o)),
    ),
    a2c: deep(
      'advantage actor-critic on short rollouts',
      onPolicy,
      { learningRate: 7e-4, layers: 2, nSteps: 5 },
      (env, o) => held(a2c(env, o)),
    ),
    trpo: deep(
      'natural-gradient steps inside a KL trust region',
      onPolicy,
      { learningRate: 1e-3, layers: 2, nSteps: 512 },
      (env, o) => held(trpo(env, o)),
    ),
    ppo: deep(
      'clipped surrogate objective over epochs of minibatches',
      onPolicy,
      { learningRate: 3e-4, layers: 2, nSteps: 256 },
      (env, o) => held(ppo(env, o)),
    ),
  },
  { tag: 'agent', default: 'ppo', label: 'policy-gradient agent', description: 'A policy-gradient agent.' },
)

const continuous: AgentProperties = {
  family: 'actor-critic',
  actions: 'continuous',
  discreteObservations: false,
  model: false,
}

/**
 * The off-policy actor-critic agents: DDPG, TD3 and SAC for continuous actions, and SAC for discrete ones, with the
 * width and depth of their networks, the learning rate and the discount.
 *
 * @index table Off-policy actor-critic agents with their knobs.
 * @example
 * ```ts
 * import { actorCriticAgents } from 'omai-engine/agents'
 * actorCriticAgents.names // => ['ddpg', 'td3', 'sac', 'sac-discrete']
 * ```
 */
export const actorCriticAgents: OptionTable<AgentBuilder, AgentProperties> = optionTable<AgentBuilder, AgentProperties>(
  {
    ddpg: deep('a deterministic actor and a Q critic', continuous, { learningRate: 1e-3, layers: 2 }, (env, o) =>
      held(ddpg(env, o)),
    ),
    td3: deep(
      'DDPG with twin critics, delayed actor updates and target smoothing',
      continuous,
      { learningRate: 1e-3, layers: 2 },
      (env, o) => held(td3(env, o)),
    ),
    sac: deep(
      'a stochastic actor maximising return and entropy',
      continuous,
      { learningRate: 3e-4, layers: 2 },
      (env, o) => held(sac(env, o)),
    ),
    'sac-discrete': deep(
      'soft actor-critic over discrete actions',
      { ...continuous, actions: 'discrete' },
      { learningRate: 3e-4, layers: 2 },
      (env, o) => held(sacDiscrete(env, o)),
    ),
  },
  { tag: 'agent', default: 'sac', label: 'actor-critic agent', description: 'An off-policy actor-critic agent.' },
)

// --------------------------------------------------------------------------------------------------------- planners

const planner: AgentProperties = { family: 'planner', actions: 'discrete', discreteObservations: true, model: true }
const planKnobs = { gamma: discount() }
const sweepKnobs = { gamma: discount(), sweeps: int(1, 50, { default: 1, label: 'sweeps per episode' }) }
const searchKnobs = {
  simulations: int(1, 1000, { default: 100, log: true, label: 'simulations per decision' }),
  gamma: real(0, 1, { default: 1, label: 'discount gamma' }),
}

/**
 * The planning agents: value and policy iteration on the environment's model (solved at the start, or a few sweeps
 * after each episode), and Monte Carlo tree search with the environment as its own model.
 *
 * @index table Planning agents with their knobs.
 * @example
 * ```ts
 * import { plannerAgents } from 'omai-engine/agents'
 * plannerAgents.names // => ['value-iteration', 'policy-iteration', 'sweeping-planner', 'mcts']
 * ```
 */
export const plannerAgents: OptionTable<AgentBuilder, AgentProperties> = optionTable<AgentBuilder, AgentProperties>(
  {
    'value-iteration': {
      description: 'solve the model by value iteration, then act greedily',
      properties: planner,
      space: dict(planKnobs),
      make: (config) => (env) => held(valueIterationAgent(env, { gamma: readKnobs(dict(planKnobs), config)('gamma') })),
    },
    'policy-iteration': {
      description: 'solve the model by policy iteration, then follow the policy',
      properties: planner,
      space: dict(planKnobs),
      make: (config) => (env) =>
        held(policyIterationAgent(env, { gamma: readKnobs(dict(planKnobs), config)('gamma') })),
    },
    'sweeping-planner': {
      description: 'a few sweeps of value iteration after each episode',
      properties: planner,
      space: dict(sweepKnobs),
      make: (config) => (env) => {
        const k = readKnobs(dict(sweepKnobs), config)
        return held(sweepingPlannerAgent(env, { gamma: k('gamma'), sweeps: k('sweeps') }))
      },
    },
    mcts: {
      description: 'Monte Carlo tree search with the environment as its own model',
      properties: { ...planner, discreteObservations: false, model: false },
      space: dict(searchKnobs),
      make: (config) => (env) => {
        const k = readKnobs(dict(searchKnobs), config)
        return held(mctsAgent(env as never, { simulations: k('simulations'), gamma: k('gamma') }))
      },
    },
  },
  { tag: 'agent', default: 'value-iteration', label: 'planning agent', description: 'A planning agent.' },
)

/**
 * Every agent of the family tables, under one tag (`agent`): what `agentMethod` chooses from.
 *
 * @index table Every agent of the family tables, for agentMethod.
 * @example
 * ```ts
 * import { agentTable } from 'omai-engine/agents'
 * agentTable.properties({ agent: 'ppo' }).family // => 'policy-gradient'
 * ```
 */
export const agentTable: OptionTable<AgentBuilder, AgentProperties> = optionTable<AgentBuilder, AgentProperties>(
  Object.fromEntries(
    [tabularAgents, valueBasedAgents, policyGradientAgents, actorCriticAgents, plannerAgents].flatMap((table) =>
      table.names.map((name) => [name, table.optionOf({ agent: name })] as const),
    ),
  ),
  { tag: 'agent', default: 'q-learning', label: 'agent', description: 'The agent that learns.' },
)

/** The hyperparameters of {@link agentMethod}. */
export interface AgentMethodOptions {
  /** The environment: a name of the registry. */
  readonly environment: string
  /** The environment's options (a map's size, a slip). */
  readonly environmentOptions?: Readonly<Record<string, unknown>>
  /** The agent: an entry of `agentTable` with its knobs (`{ agent: 'ppo', learningRate: 1e-3 }`); the knobs left out take their defaults. */
  readonly agent?: SpaceValue
  /** Stop after this many episodes. */
  readonly episodes?: number
  /** The budget in environment steps (default `episodes` times the episode length). */
  readonly steps?: number
  /** Cut episodes after this many steps (default the environment's own limit). */
  readonly maxEpisodeSteps?: number
  /** Evaluate the greedy policy every this many episodes, for `evalEpisodes` episodes (default 5). */
  readonly evalEvery?: number
  readonly evalEpisodes?: number
  /** What one session step is: an environment step (default) or an episode. */
  readonly unit?: 'step' | 'episode'
  /** The layout of a tabular agent's or a planner's states for its maps (default one row). */
  readonly grid?: GridLayout
}

// An agent's needs against an environment's spaces and model: a clear error rather than one from deep inside.
function checkFits(name: string, needs: AgentProperties, env: Env<unknown, unknown, unknown>): void {
  const actions =
    env.actionSpace.kind === 'discrete' ? 'discrete' : env.actionSpace.kind === 'box' ? 'continuous' : 'other'
  if (needs.actions !== 'both' && actions !== needs.actions)
    throw new OmaiError(
      'value',
      `agentMethod: ${name} acts in ${needs.actions} action spaces, and ${env.spec.id}'s is ${env.actionSpace.kind}`,
    )
  if (needs.discreteObservations && env.observationSpace.kind !== 'discrete')
    throw new OmaiError(
      'value',
      `agentMethod: ${name} needs discrete observations, and ${env.spec.id}'s are ${env.observationSpace.kind}`,
    )
  if (needs.model && env.model === undefined)
    throw new OmaiError('value', `agentMethod: ${name} needs the environment's model, and ${env.spec.id} has none`)
}

// The table's space with a whole configuration as its default (the option it names, at its knobs), so that a method's
// space starts where its hyperparameters are.
function spaceAt(config: ModeConfig): UnionSpace {
  const space = agentTable.space
  const name = String(config[agentTable.tag])
  const option = space.options[name] as DictSpace
  // Each knob's space with the configuration's value as its default (the knobs are numbers).
  const knobs: Record<string, Space> = Object.fromEntries(
    Object.entries(option.spaces).map(([k, s]) => [
      k,
      config[k] === undefined ? s : ({ ...s, default: config[k] } as Space),
    ]),
  )
  const at: DictSpace = { ...option, spaces: knobs }
  return { ...space, default: name, options: { ...space.options, [name]: at } }
}

/**
 * Any agent of the tables learning in any environment of the registry, as a method of the agent base: a session that
 * plays its training step by step (or episode by episode), seeks, forks and probes it, with the agent as a slot of
 * `agentTable` whose knobs are the method's configuration. The options are checked by name, `with` changes them, and
 * an agent that cannot act in the environment (continuous actions where they are discrete, a planner without a model)
 * is refused with the reason.
 *
 * @param options - The environment, the agent and its knobs, and the schedule.
 * @returns The method, with `session`, `train` and `with`.
 * @throws OmaiError with code `value` for an unknown option, an agent that is not in the table, knobs outside their
 *   space, or an agent the environment does not fit.
 * @concept agents
 * @index function Any table agent in any registry environment, as a session.
 * @example
 * ```ts
 * import { agentMethod } from 'omai-engine/agents'
 * const method = agentMethod({ environment: 'frozenLake', agent: { agent: 'sarsa', alpha: 0.5 }, episodes: 5 })
 * method.train({ seed: 1 }).returns.length // => 5
 * ```
 */
export function agentMethod(options: AgentMethodOptions): AgentMethod<AgentMethodOptions, unknown, unknown, unknown> {
  return agentMethodWith(options, {})
}

/** {@link agentMethod} with the channels its sessions record. */
function agentMethodWith(
  options: AgentMethodOptions,
  choices: AgentMethodChoices,
): AgentMethod<AgentMethodOptions, unknown, unknown, unknown> {
  checkOptions('agentMethod', options, {
    environment: 'string',
    environmentOptions: 'any',
    agent: 'any',
    episodes: 'number',
    steps: 'number',
    maxEpisodeSteps: 'number',
    evalEvery: 'number',
    evalEpisodes: 'number',
    unit: ['step', 'episode'],
    grid: 'any',
  })
  const given = options.agent ?? {}
  const name =
    typeof given === 'object' && given !== null && !Array.isArray(given) ? (given as ModeConfig)['agent'] : undefined
  if (name !== undefined && (typeof name !== 'string' || !agentTable.names.includes(name)))
    throw new OmaiError(
      'value',
      `agentMethod: ${String(name)} is not an agent of the table (${agentTable.names.join(', ')})`,
    )
  const agent = completeOption(agentTable, given)
  if (!contains(agentTable.space, agent))
    throw new OmaiError(
      'value',
      `agentMethod: the knobs of ${String((agent as ModeConfig)['agent'])} are outside their space`,
    )
  const hyper: AgentMethodOptions = { ...options, agent }
  const chosen = agentTable.optionOf(agent)
  const method = defineAgentMethod<AgentMethodOptions, unknown, unknown, unknown>(
    {
      name: `${chosen.name}/${options.environment}`,
      defaults: hyper,
      hyperSpace: (h) => dict({ agent: spaceAt(h.agent as ModeConfig) }),
      environment: (h) =>
        h.environmentOptions === undefined ? h.environment : { id: h.environment, options: h.environmentOptions },
      agent: (env, h, key) => {
        const option = agentTable.optionOf(h.agent)
        checkFits(option.name, option.properties, env)
        return agentTable.make(h.agent)(env, key) as Agent<unknown, unknown, unknown>
      },
      schedule: (h) => ({
        ...(h.episodes === undefined ? {} : { episodes: h.episodes }),
        ...(h.steps === undefined ? {} : { steps: h.steps }),
        ...(h.maxEpisodeSteps === undefined ? {} : { maxEpisodeSteps: h.maxEpisodeSteps }),
        ...(h.evalEvery === undefined ? {} : { evalEvery: h.evalEvery }),
        ...(h.evalEpisodes === undefined ? {} : { evalEpisodes: h.evalEpisodes }),
        ...(h.unit === undefined ? {} : { unit: h.unit }),
      }),
      ...(options.grid === undefined ? {} : { grid: () => options.grid as GridLayout }),
    },
    hyper,
    choices,
  )
  // A change is checked as the options are, and the agent made whole again; a choice of channels is checked by the method.
  return {
    ...method,
    with: (changes) => agentMethodWith(estimatorOptions('agentMethod', options, changes), choices),
    withObservables: (c) => {
      method.withObservables(c)
      return agentMethodWith(options, c)
    },
  }
}
