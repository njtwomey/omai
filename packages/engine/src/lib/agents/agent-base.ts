/**
 * The agent base: a method whose run is an agent learning in an environment. A particular declares the environment
 * (a registry name with options, or a definition), the agent (one of this domain's, built over the environment), and the
 * schedule (episodes or steps, the steps of an episode, how often and how long to evaluate); the base owns the loop
 * (`trainingAlgorithm`, one step an environment step or, as an option, an episode), the standard paths
 * (`episode/return`, `episode/length`, `train/loss`, `agent/<statistic>`, `eval/return`, `env/frame`), the typed
 * channels of an observable agent (`learn/...` and `act/...`: those the particular switched on are recorded by default,
 * and a session's `logs` may name any of them; in episode units each holds the episode's last step), what each step's
 * transition held (`rl/observation` and `rl/action`, when `logs` names them), the probes (an evaluation episode as an
 * `episodes` record at any step, and for tabular agents the value and action maps as `valueGrids`), serialisation of
 * the whole run state so a session can seek, and `method`, `session` and `train`. A method lists what a run can record
 * as a channel table by side (`channels`: `fit` for the run's channels and the agent's statistics, `learn` and `act` for
 * the agent's own) and takes a choice of them as every estimator does (`withObservables`). `agentSession` is the same
 * for an agent and an environment already made, with nothing to declare.
 *
 * @index structure Agent base: an RL agent learning in an environment, as a session.
 */

import { lookup, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { environmentRegistry } from '../environments/index.ts'
import {
  extendSession,
  type PassedSessionOptions,
  passedSessionOptions,
  type SessionWith,
} from '../estimator/bases/session-verbs.ts'
import { checkOptions, estimatorOptions } from '../estimator/options.ts'
import { type Exposition, valueGrids } from '../exposition/index.ts'
import { foldIn, type Key, key as makeKey } from '../random/index.ts'
import {
  type Agent,
  type Env,
  type EnvDefinition,
  greedyPolicyOf,
  make,
  mdpFromEnv,
  type Policy,
  recentEpisodes,
  runEpisode,
  suboptimality,
  type TrainingTransitionChannels,
  type TrainState,
  type Transition,
  timeLimit,
  trainingAlgorithm,
  trainingChannels,
  trainingTransitionChannels,
  valueIteration,
  withAllChannels,
} from '../rl/index.ts'
import { type DictSpace, dict, type SpaceValue } from '../space/index.ts'
import {
  type Algorithm,
  buildKeyOf,
  type ChannelChoices,
  type ChannelIndex,
  type ChannelInfo,
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  channelInfo,
  channelLogs,
  channelSources,
  defineMethod,
  derived,
  event,
  frame,
  Log,
  type LogContext,
  type LogSpec,
  type LogValue,
  type Method,
  type RealSteps,
  type Run,
  type RunStatus,
  type Session,
  type Stepped,
  type Subscription,
  scalar,
  session,
  stateToJson,
  stepChannels,
  withBuildKey,
  withParentRun,
} from '../trace/index.ts'
import { episodeRecordOf, type GridLayout, type GridMaps, gridMaps } from './_agent-base.ts'

export type { SessionWith } from '../estimator/bases/session-verbs.ts'
export type { GridLayout } from './_agent-base.ts'

/** Where an environment comes from: a registry name (with options), a definition, or an environment already made. */
export type EnvironmentChoice<O, A> =
  | string
  | EnvDefinition<unknown, O, A>
  | Env<unknown, O, A>
  | { readonly id: string; readonly options?: Readonly<Record<string, unknown>> }

/** The schedule of an agent's run, declared from its hyperparameters. */
export interface AgentSchedule {
  /** Stop after this many episodes. */
  readonly episodes?: number
  /** The budget in environment steps (default `episodes` times the episode length). */
  readonly steps?: number
  /** Cut episodes after this many steps (default the environment's own limit). */
  readonly maxEpisodeSteps?: number
  /** Evaluate the greedy policy every this many episodes, for `evalEpisodes` episodes (default 5), as `eval/return`. */
  readonly evalEvery?: number
  readonly evalEpisodes?: number
  /** What one session step is: an environment step (default) or an episode. */
  readonly unit?: 'step' | 'episode'
}

/**
 * The paths of a session of the agent base: the particular's own (`K`) and the base's (`episode/...`, `eval/return`,
 * `eval/episode`, `train/loss`, `rl/episode/end`, `rl/observation`, `rl/action`, `env/frame`, `agent/<statistic>` for
 * the agent's own, `learn/...` and `act/...` for an observable agent's channels, and the maps of a tabular agent). With `K` left at `string` every path is
 * allowed.
 *
 * @example
 * ```ts
 * import type { AgentPath } from 'omai-engine/agents'
 * type P = AgentPath<'dqn/replay'>   // 'dqn/replay' | 'episode/return' | 'episode/length' | ...
 * ```
 */
export type AgentPath<K extends string = string> =
  | K
  | 'reward'
  | 'return'
  | 'episode/return'
  | 'episode/length'
  | 'rl/episode/end'
  | 'rl/observation'
  | 'rl/action'
  | 'env/frame'
  | 'eval/return'
  | 'eval/episode'
  | 'eval/optimality-gap'
  | 'train/loss'
  | `agent/${string}`
  | `learn/${string}`
  | `act/${string}`
  | 'agent/value-map'
  | 'agent/action-map'

/**
 * What a particular declares over the agent base. The last parameter is the type of the paths it adds to the base's
 * (`string` by default: unchecked); type them as for the iterative base (`IterativeParticular`).
 */
export interface AgentParticular<H extends object, G, O, A, K extends string = string> {
  readonly name: string
  readonly defaults: H
  readonly hyperSpace?: (hyper: H) => DictSpace
  environment(hyper: H): EnvironmentChoice<O, A>
  /** The agent over the made environment (deep agents take the key to initialise their networks). */
  agent(env: Env<unknown, O, A>, hyper: H, key: Key): Agent<G, O, A>
  schedule(hyper: H): AgentSchedule
  /** The layout of a tabular agent's states for `agent/value-map` and `agent/action-map` (default one row). */
  grid?(hyper: H): GridLayout
  /** What the state can tell beyond the standard paths. */
  contract?(hyper: H): Contract<TrainState<G, unknown, O>, K>
  readonly projections?: Readonly<Record<string, (run: Run, hyper: H) => Exposition | undefined>>
  /** What a run keeps by default (default the returns, lengths, the agent's loss and evaluations). */
  readonly logs?: Subscription<NoInfer<AgentPath<K>>>
}

/** A session of an agent's run: the verbs of a session, and the agent and its greedy policy at any reached step. */
export type AgentSession<G, O, A, K extends string = string> = SessionWith<
  TrainState<G, unknown, O>,
  { agentAt(t: number): G; policyAt(t: number): Policy<O, A> },
  K
>

/** The outcome of {@link AgentMethod.train}: the agent, the returns and the tape. */
export interface AgentTrained<G, O> {
  readonly agent: G
  readonly state: TrainState<G, unknown, O>
  readonly returns: readonly number[]
  readonly lengths: readonly number[]
  readonly evaluations: TrainState<G, unknown, O>['evaluations']
  readonly status: RunStatus | undefined
  readonly run: Run
  readonly exposition: readonly Exposition[]
}

/** What every run of the agent base can record, beside the agent's own channels and statistics. */
export interface AgentRunChannels extends TrainingTransitionChannels {
  readonly 'episode/return': RealSteps
  readonly 'episode/length': CountSteps
  readonly 'eval/return': RealSteps
  readonly 'train/loss': RealSteps
  readonly reward: RealSteps
  readonly return: RealSteps
}

/** An agent's own statistics (its `metrics`: epsilon, a loss, a TD error), as `agent/<name>`. */
export type AgentStatChannels = Readonly<Record<`agent/${string}`, RealSteps>>

/**
 * The channels of a run of the agent base, as a table: the returns and lengths of the episodes, the greedy evaluations,
 * the loss, the reward and the return so far, and what each step's transition held. A run records the episodes, the
 * evaluations and the loss by default; `withObservables` chooses.
 *
 * @concept log-contract
 * @example
 * ```ts
 * import { agentRunChannels } from 'omai-engine/agents'
 * agentRunChannels['episode/return'].description // => 'return of each finished episode'
 * ```
 */
export const agentRunChannels: ChannelTable<AgentRunChannels> = {
  'episode/return': stepChannels.real('return of each finished episode', 'higher'),
  'episode/length': stepChannels.integer('steps of each finished episode'),
  'eval/return': stepChannels.real('mean return of the greedy policy (with an evaluation schedule)', 'higher'),
  'train/loss': stepChannels.real('the agent’s loss (an agent that has one)', 'lower'),
  reward: trainingChannels.reward,
  return: trainingChannels.return,
  ...trainingTransitionChannels,
}

/**
 * What a method of the agent base can record, by side: `fit`, the run's channels (those this agent's run has: an
 * evaluation only with a schedule, a loss only for an agent with one) and the agent's statistics as `agent/<name>`;
 * `learn` and `act`, the agent's own typed channels (none for an agent without them).
 */
export interface AgentMethodChannels {
  readonly fit: Partial<ChannelIndex<AgentRunChannels>> & Readonly<Record<`agent/${string}`, ChannelInfo>>
  readonly learn: Readonly<Record<string, ChannelInfo>>
  readonly act: Readonly<Record<string, ChannelInfo>>
}

/**
 * Which channels a method of the agent base records, as an estimator's `withObservables` takes them: `fit` replaces what a
 * run keeps by default (the episodes, the evaluations, the loss) with the choice; `learn` and `act` switch on the agent's
 * own channels, beside those the agent switched on itself. A choice is `true`, `false`, a `Log` or `'all'`.
 */
export interface AgentMethodChoices {
  readonly fit?: ChannelChoices<AgentRunChannels & AgentStatChannels>
  readonly learn?: ChannelChoices<Readonly<Record<`learn/${string}`, Stepped<unknown>>>>
  readonly act?: ChannelChoices<Readonly<Record<`act/${string}`, Stepped<unknown>>>>
}

/** A method on the agent base. The last parameter is the type of the paths the particular adds to the base's. */
export interface AgentMethod<H extends object, G, O, A, K extends string = string> {
  readonly name: string
  readonly hyper: H
  /** What a run can record, by side, with a description and type of each channel. */
  readonly channels: AgentMethodChannels
  /** The same method with these channels recorded by its sessions (see {@link AgentMethodChoices}). */
  withObservables(choices: AgentMethodChoices): AgentMethod<H, G, O, A, K>
  method(): Method<TrainState<G, unknown, O>, Config, AgentPath<K>>
  /** A session of the run: advance, seek, probe and fork it, and read the agent at any step. */
  session(options?: AgentSessionOptions<AgentPath<K>>): AgentSession<G, O, A, AgentPath<K>>
  /** The run to completion with the method's defaults. */
  train(options?: AgentSessionOptions<AgentPath<K>>): AgentTrained<G, O>
  with(changes: Partial<H>): AgentMethod<H, G, O, A, K>
}

/**
 * Options of {@link AgentMethod.session}: every option of trace's `session` but the two the base sets itself (`config`
 * and `data`; see `PassedSessionOptions`), so the caller chooses `checkpointEvery` (how often the whole run state,
 * agent and environment, is kept for seeking and forking; each checkpoint costs its size), `past: false` (none: an
 * earlier step is the run replayed from its start), `start` and the rest. What the base fills in when it is left out:
 * the key (`key`, else `key(seed)`, else the default context's key for the agent's name), `steps` (the method's
 * budget), `mode` (`live`) and `logs` (the method's). The first parameter is the type of the session's paths
 * (`logs` keys are checked), the second the state a `start` gives.
 */
export type AgentSessionOptions<K extends string = string, S = unknown> = PassedSessionOptions<S, K>

const metricNames = (agent: Agent<unknown, never, never>): string[] => Object.keys(agent.metrics ?? {})

/**
 * A method over the agent base.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @param choices - The channels its sessions record (default the episodes, the evaluations and the loss).
 * @returns The method, with `session`, `train`, `channels` and `withObservables`.
 * @concept log-contract
 * @example
 * ```ts
 * import { defineAgentMethod } from 'omai-engine/agents'
 * import { qLearning } from 'omai-engine/agents'
 * import { metricSeries } from 'omai-engine/trace'
 * const q = defineAgentMethod({
 *   name: 'q-learning/frozen-lake', defaults: { alpha: 0.2 },
 *   environment: () => 'frozenLake',
 *   agent: (env, h) => qLearning(env, { alpha: h.alpha, gamma: 0.95, epsilon: 0.2 }),
 *   schedule: () => ({ episodes: 20 }),
 * })
 * metricSeries(q.train().run, 'episode/return').values.length // => 20
 * ```
 */
export function defineAgentMethod<H extends object, G, O, A, K extends string = string>(
  p: AgentParticular<H, G, O, A, K>,
  hyper: H = p.defaults,
  choices: AgentMethodChoices = {},
): AgentMethod<H, G, O, A, K> {
  const space: DictSpace = p.hyperSpace?.(hyper) ?? dict({})
  const knobs = Object.keys(space.spaces)
  const hyperOf = (c: Config): H => ({ ...hyper, ...c }) as H
  const configOf = (h: H): Config =>
    Object.fromEntries(knobs.map((k) => [k, (h as Record<string, unknown>)[k] as SpaceValue])) as Config
  const envOf = (h: H): Env<unknown, O, A> => {
    const choice = p.environment(h)
    const limit = p.schedule(h).maxEpisodeSteps
    if (typeof choice !== 'string' && 'step' in choice) return limit === undefined ? choice : timeLimit(choice, limit)
    const named = typeof choice === 'string' ? { id: choice } : 'create' in choice ? undefined : choice
    const config = limit === undefined ? {} : { maxEpisodeSteps: limit }
    if (named === undefined) return make(choice as EnvDefinition<unknown, O, A>, undefined, config)
    const entry = lookup(environmentRegistry, named.id)
    if (entry.multiAgent !== undefined)
      throw new OmaiError('value', `${p.name}: ${named.id} is a multi-agent environment`)
    return make(
      entry.definition as EnvDefinition<unknown, O, A>,
      'options' in named ? named.options : undefined,
      config,
    )
  }
  const cache = new Map<string, { env: Env<unknown, O, A>; agent: Agent<G, O, A> }>()
  const partsOf = (h: H, key: Key): { env: Env<unknown, O, A>; agent: Agent<G, O, A> } => {
    const id = `${JSON.stringify(h)}|${key.words.join(',')}`
    const env = cache.get(id)?.env ?? envOf(h)
    // What the agent builds without a key of its own (its networks' modules) takes one from the build key.
    const parts = cache.get(id) ?? { env, agent: withBuildKey(key, () => p.agent(env, h, foldIn(key, 2))) }
    cache.set(id, parts)
    return parts
  }
  const budget = (h: H, env: Env<unknown, O, A>): number => {
    const s = p.schedule(h)
    if (s.unit === 'episode') {
      if (s.episodes === undefined) throw new OmaiError('value', `${p.name}: an episode unit needs schedule.episodes`)
      return s.episodes
    }
    const length = s.maxEpisodeSteps ?? env.spec.maxEpisodeSteps ?? 1000
    const steps = s.steps ?? (s.episodes === undefined ? undefined : s.episodes * length)
    if (steps === undefined) throw new OmaiError('value', `${p.name}: give schedule.episodes or schedule.steps`)
    return steps
  }
  const algorithmOf = (h: H, key: Key): Algorithm<TrainState<G, unknown, O>, AgentPath> => {
    const { env, agent } = partsOf(h, key)
    const s = p.schedule(h)
    // Every channel can be written; the session's subscription says which are. The agent writes into `held`, and the
    // session step logs what is held at its own step (in episode units, the last environment step of the episode).
    const recorded = withAllChannels(agent)
    const { recording } = recorded
    const held = new Map<string, LogValue>()
    let session: Pick<LogContext, 'wants'> = { wants: () => false }
    let keepsMessages: (path: string) => boolean = () => false
    const sink: Pick<LogContext, 'wants' | 'log'> = {
      wants: (path) => session.wants(path),
      log: (path, value) => {
        held.set(path, value)
      },
    }
    // What the step's transition held, read off the training step's `learn` (an evaluation episode never learns).
    const hold = (transition: Transition<O, A>): void => {
      for (const name of ['rl/observation', 'rl/action'] as const) {
        if (!(session.wants(name) && keepsMessages(name))) continue
        held.set(name, stateToJson(name === 'rl/action' ? transition.action : transition.observation))
      }
    }
    const watched: Agent<G, O, A> = {
      ...recorded,
      learn: (state, transition, k) => {
        hold(transition)
        return recorded.learn(state, transition, k)
      },
      ...(recording === undefined
        ? {}
        : {
            recording: {
              ...recording,
              act: (a, state, observation, k) => recording.act(a, state, observation, k, sink),
              learn: (a, state, transition, k) => {
                hold(transition)
                return recording.learn(a, state, transition, k, sink)
              },
            },
          }),
    }
    const inner = trainingAlgorithm(env, watched, {
      checkpoints: false,
      ...(s.episodes === undefined ? {} : { episodes: s.episodes }),
      ...(s.evalEvery === undefined ? {} : { evalEvery: s.evalEvery }),
      ...(s.evalEpisodes === undefined ? {} : { evalEpisodes: s.evalEpisodes }),
    })
    return {
      ...inner,
      name: p.name,
      // What the agent runs inside its first state (a planner's solve) is a child of the session's run.
      init: (k, watching, run) => withParentRun(run, () => inner.init(k, watching, run)),
      step: (st, ctx) => {
        session = ctx
        keepsMessages = (path) => ctx.run.wants('message', path)
        held.clear()
        // What the agent runs inside a step (its update epochs, a plan) is a child of the step's run.
        let next = withParentRun(ctx.run, () => inner.step(st, ctx))
        while (s.unit === 'episode' && next.episode === st.episode && inner.done?.(next, ctx.t) === undefined)
          next = withParentRun(ctx.run, () => inner.step(next, ctx))
        for (const [path, value] of held) ctx.log(path as AgentPath, value)
        if (next.episode > st.episode) {
          const last = recentEpisodes(next, 1)
          ctx.log('episode/return', last.returns[0] ?? 0)
          ctx.log('episode/length', last.lengths[0] ?? 0)
        }
        const evaluated = next.evaluations.at(-1)
        if (next.evaluations.length > st.evaluations.length && evaluated !== undefined)
          ctx.log('eval/return', evaluated.meanReturn)
        if (agent.stats !== undefined && ctx.run.enabled) {
          for (const [name, value] of Object.entries(agent.stats(next.agent))) {
            // A statistic is logged under the metric the agent declares for it: one it does not declare is the
            // agent's error, named here rather than as a path missing from the contract.
            if (agent.metrics?.[name] === undefined)
              throw new OmaiError('value', `${agent.name}: the statistic '${name}' is not among the agent's metrics`)
            ctx.log(`agent/${name}`, value)
            if (name === 'loss') ctx.log('train/loss', value)
          }
        }
        return next
      },
    }
  }
  // The run's channels this agent's run has (an evaluation only with a schedule, a loss only for an agent with one), and
  // the agent's statistics as `agent/<name>`.
  const fitTableOf = (h: H, agent: Agent<G, O, A>): ChannelTable<unknown> => {
    const s = p.schedule(h)
    const { 'eval/return': evaluated, 'train/loss': loss, reward, ...always } = agentRunChannels
    const stats = metricNames(agent as Agent<unknown, never, never>).map((name) => [
      `agent/${name}`,
      stepChannels.real(agent.metrics?.[name]?.description ?? name),
    ])
    return {
      ...always,
      ...(s.unit === 'episode' ? {} : { reward }),
      ...(s.evalEvery === undefined ? {} : { 'eval/return': evaluated }),
      ...(agent.metrics?.['loss'] === undefined ? {} : { 'train/loss': loss }),
      ...Object.fromEntries(stats),
    } as ChannelTable<unknown>
  }
  // One side of the agent's own channels (`learn/` or `act/`), empty for an agent without them.
  const sideOf = (agent: Agent<G, O, A>, prefix: string): ChannelTable<unknown> =>
    Object.fromEntries(
      Object.entries((withAllChannels(agent).recording?.table ?? {}) as object).filter(([name]) =>
        name.startsWith(prefix),
      ),
    ) as ChannelTable<unknown>
  // What `withObservables` chose, as subscriptions: the run's (in place of its defaults) and the agent's own.
  const chosenOf = (
    c: AgentMethodChoices,
    h: H,
    agent: Agent<G, O, A>,
  ): { readonly fit?: Readonly<Record<string, LogSpec>>; readonly own: Readonly<Record<string, LogSpec>> } => ({
    ...(c.fit === undefined ? {} : { fit: channelLogs(fitTableOf(h, agent), c.fit as never, p.name) }),
    own: {
      ...channelLogs(sideOf(agent, 'learn/'), c.learn as never, p.name),
      ...channelLogs(sideOf(agent, 'act/'), c.act as never, p.name),
    },
  })
  // The channels each contract's agent has switched on, which the session keeps by default, and the run's channels
  // `withObservables` chose in place of the defaults.
  const switchedOn = new WeakMap<object, Readonly<Record<string, LogSpec>>>()
  const fitChosen = new WeakMap<object, Readonly<Record<string, LogSpec>>>()
  const contractOf = (h: H, key: Key): Contract<TrainState<G, unknown, O>, AgentPath<K>> => {
    const { env, agent } = partsOf(h, key)
    const s = p.schedule(h)
    const out: Record<string, Contract<TrainState<G, unknown, O>>[string]> = {
      'episode/return': scalar({ description: 'return of each finished episode', direction: 'higher' }),
      'episode/length': scalar({ description: 'steps of each finished episode' }),
      'rl/episode/end': event({
        description: trainingChannels['rl/episode/end'].description,
        context: { episode: 'index', return: 'its return', length: 'its steps' },
        episodes: true,
      }),
      ...channelSources(trainingTransitionChannels),
      'env/frame': frame({ description: 'the environment’s scene' }),
      // The return so far of the episode under way, as the training loop observes it at every step.
      return: channelSources(trainingChannels).return,
    }
    // The reward of each environment step, which the training loop writes at its step: a session step is one only in
    // step units (in episode units an episode's rewards are its `episode/return`).
    if (s.unit !== 'episode') out['reward'] = channelSources(trainingChannels).reward
    if (s.evalEvery !== undefined)
      out['eval/return'] = scalar({ description: 'mean return of the greedy policy', direction: 'higher' })
    for (const name of metricNames(agent as Agent<unknown, never, never>))
      out[`agent/${name}`] = scalar({ description: agent.metrics?.[name]?.description ?? name })
    if (agent.metrics?.['loss'] !== undefined)
      out['train/loss'] = scalar({ description: 'the agent’s loss', direction: 'lower' })
    out['eval/episode'] = derived<TrainState<G, unknown, O>>({
      description: 'one greedy episode from the agent at this step, as an episodes record (args: seed)',
      cost: 'dear',
      compute: (st, args) => {
        const seed = (args as { readonly seed?: number } | undefined)?.seed ?? 0
        const ep = runEpisode(env, greedyPolicyOf(agent, st.agent), makeKey(seed), {
          maxSteps: s.maxEpisodeSteps ?? env.spec.maxEpisodeSteps ?? 1000,
        })
        return episodeRecordOf(env.spec.id, agent.name, st.episode, ep, gridMaps(st.agent, p.grid?.(h)))
      },
    })
    // Where the environment has a model, its optimum is known: the greedy policy's distance from it, at the agent's
    // discount (`config.gamma`, else 0.99). At discount 1 a greedy policy that never ends has no value: null.
    const model = env.model
    if (model !== undefined) {
      const given = (agent.config as { readonly gamma?: unknown } | null | undefined)?.gamma
      const gamma = typeof given === 'number' ? given : 0.99
      let optimal: readonly number[] | undefined
      out['eval/optimality-gap'] = derived<TrainState<G, unknown, O>>({
        description:
          'the optimal value of the start less the greedy policy’s exact value (an environment with a model)',
        cost: 'dear',
        compute: (st) => {
          optimal ??= valueIteration(mdpFromEnv(env, gamma), { tol: 1e-12 }).V
          const greedy = (o: O): A => agent.greedy(st.agent, o)
          if (gamma < 1) return suboptimality(env, greedy, { gamma, optimal }).gap
          try {
            return suboptimality(env, greedy, { gamma, optimal }).gap
          } catch {
            return null
          }
        },
      })
    }
    // Only a tabular agent or a planner has maps, so only theirs declare the paths: what the agent starts from says.
    const mapsOf = (st: TrainState<G, unknown, O>): GridMaps => {
      const maps = gridMaps(st.agent, p.grid?.(h))
      if (maps === undefined) throw new OmaiError('value', `${p.name}: the agent's state has no value or action maps`)
      return maps
    }
    if (gridMaps(agent.init(foldIn(key, 3)), p.grid?.(h)) !== undefined) {
      out['agent/value-map'] = derived<TrainState<G, unknown, O>>({
        description: 'a tabular agent’s or a planner’s state values as a grid',
        compute: (st) => valueGrids({ grids: [{ name: 'value', values: mapsOf(st).value }], valueName: 'value' }),
      })
      out['agent/action-map'] = derived<TrainState<G, unknown, O>>({
        description:
          'a tabular agent’s action values, one grid per action, and its greedy action (a planner’s: the action)',
        compute: (st) => valueGrids({ grids: mapsOf(st).actions, valueName: 'action value', diverging: true }),
      })
    }
    // The agent's statistics and channels depend on the agent, so `out` is a plain record of `AgentPath` keys.
    const full = {
      ...out,
      ...withAllChannels(agent).recording?.sources,
      ...(p.contract?.(h) ?? {}),
    } as Contract<TrainState<G, unknown, O>, AgentPath<K>>
    const chosen = chosenOf(choices, h, agent)
    switchedOn.set(full, { ...(agent.recording?.logs ?? {}), ...chosen.own })
    if (chosen.fit !== undefined) fitChosen.set(full, chosen.fit)
    return full
  }
  // What an agent logs by default follows the paths of the contract the session is made with.
  const defaultLogs = (known: Contract<TrainState<G, unknown, O>, AgentPath<K>>): Subscription<AgentPath<K>> => {
    const out: Record<string, ReturnType<typeof Log>> = {}
    for (const path of ['episode/return', 'episode/length', 'eval/return', 'train/loss'])
      if (path in known) out[path] = Log()
    return out as Subscription<AgentPath<K>>
  }
  // The particular's default logs, or the base's, with the channels its agent switched on.
  const keptByDefault = (known: Contract<TrainState<G, unknown, O>, AgentPath<K>>): Subscription<AgentPath<K>> => {
    const own: Subscription<AgentPath<K>> =
      (fitChosen.get(known) as Subscription<AgentPath<K>> | undefined) ?? p.logs ?? defaultLogs(known)
    const on = switchedOn.get(known) ?? {}
    if (Object.keys(on).length === 0 || own === 'all') return own
    return { ...on, ...(typeof own === 'string' ? {} : own) } as Subscription<AgentPath<K>>
  }
  const method = (): Method<TrainState<G, unknown, O>, Config, AgentPath<K>> =>
    defineMethod<TrainState<G, unknown, O>, Config, AgentPath<K>>({
      name: p.name,
      config: space,
      make: (c, key) => algorithmOf(hyperOf(c), key),
      contract: (c, key) => contractOf(hyperOf(c), key),
      defaults: keptByDefault,
      ...(p.projections === undefined
        ? {}
        : {
            projections: Object.fromEntries(
              Object.entries(p.projections).map(([n, f]) => [n, (run: Run) => f(run, hyper)]),
            ),
          }),
    })
  const sessionOf = (options: AgentSessionOptions<AgentPath<K>>): AgentSession<G, O, A, AgentPath<K>> => {
    // The one rule for a missing key (the key, else key(seed), else the context's key for the name).
    const root = resolveKey(options, p.name)
    // The environment and agent the session will run, built here so that what the particular rejects is its own error,
    // before the session's checks of the configuration; the session reads these same ones, and the environment that
    // sizes the run is the one the run uses.
    const { env } = partsOf(hyper, buildKeyOf(root))
    const steps = options.steps ?? budget(hyper, env)
    // Every option the caller gave is passed on; the base sets the configuration and fills in what was left out.
    const s = session(method(), {
      ...(passedSessionOptions(options) as PassedSessionOptions<TrainState<G, unknown, O>, AgentPath<K>>),
      key: root,
      config: configOf(hyper),
      logs: options.logs ?? 'defaults',
      mode: options.mode ?? 'live',
      steps,
    })
    const agentOf = (inner: Session<TrainState<G, unknown, O>, Config, AgentPath<K>>, t: number): G =>
      inner.stateAt(t).agent
    return extendSession(s, (inner) => {
      const { agent } = partsOf(hyperOf(inner.config), buildKeyOf(root))
      return {
        agentAt: (t: number): G => agentOf(inner, t),
        policyAt: (t: number): Policy<O, A> => greedyPolicyOf(agent, agentOf(inner, t)),
      }
    })
  }
  // The environment and agent a listing or a choice is read from (any key builds the same tables).
  const listed = (): Agent<G, O, A> => partsOf(hyper, makeKey(0)).agent
  return {
    name: p.name,
    hyper,
    // Each side is read when first asked for (the agent is built then), so a copy of the method builds nothing.
    channels: {
      get fit(): AgentMethodChannels['fit'] {
        return channelInfo('fit', fitTableOf(hyper, listed())) as AgentMethodChannels['fit']
      },
      get learn(): AgentMethodChannels['learn'] {
        return channelInfo('learn', sideOf(listed(), 'learn/'))
      },
      get act(): AgentMethodChannels['act'] {
        return channelInfo('act', sideOf(listed(), 'act/'))
      },
    },
    withObservables: (c) => {
      // A name the run or the agent does not have is refused here, when the method is made, not at its first session.
      chosenOf(c, hyper, listed())
      return defineAgentMethod(p, hyper, c)
    },
    method,
    session: (options = {}) => sessionOf(options),
    train: (options = {}) => {
      const s = sessionOf({ ...options, mode: 'eager' })
      const st = s.state
      const run = s.run()
      const records = Object.values(p.projections ?? {}).flatMap((f) => f(run, hyper) ?? [])
      return {
        agent: st.agent,
        state: st,
        returns: st.returns,
        lengths: st.lengths,
        evaluations: st.evaluations,
        status: s.status,
        run,
        exposition: records,
      }
    },
    with: (changes) => defineAgentMethod(p, estimatorOptions(p.name, hyper, changes), choices),
  }
}

/** Options of {@link agentSession}: the run as `trainAgent` takes it, and the session's own options. */
export interface ReadySessionOptions extends AgentSessionOptions<AgentPath> {
  /** Stop after this many episodes. */
  readonly episodes?: number
  /** The budget in environment steps (default `episodes` times the environment's step limit). */
  readonly maxSteps?: number
  /** Evaluate the greedy policy every this many episodes, for `evalEpisodes` episodes (default 5), as `eval/return`. */
  readonly evalEvery?: number
  readonly evalEpisodes?: number
  /** The layout of a tabular agent's states for `agent/value-map` and `agent/action-map` (default one row). */
  readonly grid?: GridLayout
}

/**
 * A session of an agent's training run for any agent and environment, with nothing to declare: advance and seek it,
 * read the agent and its greedy policy at any step (`agentAt`, `policyAt`), fork it, probe a greedy episode from any
 * point, and name in `logs` what to keep (the channels an observable agent has switched on are kept by default). The
 * run is `trainAgent`'s: the same key gives the same actions, returns and agent at every step.
 *
 * @param env - The environment, as made (with its time limit).
 * @param agent - The agent.
 * @param options - `episodes` or `maxSteps`, evaluations, and the session's `seed`, `key`, `logs` and `mode`.
 * @returns The session.
 * @throws OmaiError with code `value` when neither `episodes` nor `maxSteps` is given.
 * @concept log-contract
 * @index function A session of any agent's training run, with agentAt and fork.
 * @example
 * ```ts
 * import { agentSession } from 'omai-engine/agents'
 * import { qLearning } from 'omai-engine/agents'
 * import { frozenLake } from 'omai-engine/environments'
 * import { make, trainAgent } from 'omai-engine/rl'
 * const env = make(frozenLake)
 * const agent = qLearning(env, { gamma: 0.95 })
 * const s = agentSession(env, agent, { maxSteps: 200, seed: 1 })
 * s.advance()
 * const trained = trainAgent(env, agent, { maxSteps: 50, seed: 1 })
 * s.agentAt(50).Q.join() === trained.agent.Q.join() // => true
 * ```
 */
export function agentSession<G, O, A>(
  env: Env<unknown, O, A>,
  agent: Agent<G, O, A>,
  options: ReadySessionOptions,
): AgentSession<G, O, A, AgentPath> {
  checkOptions('agentSession', options, {
    episodes: 'number',
    maxSteps: 'number',
    evalEvery: 'number',
    evalEpisodes: 'number',
    grid: 'any',
    seed: 'number',
    key: 'any',
    logs: 'any',
    mode: 'any',
    steps: 'number',
    checkpointEvery: 'number',
    past: 'boolean',
    inner: 'any',
    parent: 'any',
    start: 'any',
    timing: 'any',
  })
  const { episodes, maxSteps, evalEvery, evalEpisodes, grid, ...rest } = options
  if (episodes === undefined && maxSteps === undefined)
    throw new OmaiError('value', 'agentSession: give episodes or maxSteps')
  const schedule: AgentSchedule = {
    ...(episodes === undefined ? {} : { episodes }),
    ...(maxSteps === undefined ? {} : { steps: maxSteps }),
    ...(evalEvery === undefined ? {} : { evalEvery }),
    ...(evalEpisodes === undefined ? {} : { evalEpisodes }),
  }
  return defineAgentMethod<object, G, O, A>({
    name: `${agent.name}/${env.spec.id}`,
    defaults: {},
    environment: () => env,
    agent: () => agent,
    schedule: () => schedule,
    ...(grid === undefined ? {} : { grid: () => grid }),
  }).session(rest)
}
