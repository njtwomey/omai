/**
 * The training loop of reinforcement learning (stable-baselines3's `learn`): an agent acts, the environment steps and
 * the agent learns, as a traced algorithm with periodic greedy evaluations and checkpoints. Any episode of a run can be
 * rebuilt with its rendered frames by deterministic replay from the nearest checkpoint.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key, key as makeKey } from '../random/index.ts'
import type { Scene } from '../scene/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  channelLogs,
  channelSources,
  channels,
  defaultLogContext,
  type LogContext,
  nullTracer,
  type RealSteps,
  type RunOptions,
  recordedRun,
  runAlgorithm,
  type StepContext,
  type Stepped,
  startRun,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  stepContext,
  valueTypes,
  type WrittenChoices,
  withContract,
} from '../trace/index.ts'
import { divergedReturn, emptyHead, type Head, headOf, pushHead, withHeads } from './_history.ts'
import { type Agent, actAndRecord, greedyPolicyOf, learnAndRecord } from './agent.ts'
import { type Env, resetAfter } from './env.ts'
import type { AgentObserved, NoAgentChannels, ObservableAgent } from './observable-agent.ts'
import { type Episode, evaluatePolicy } from './rollout.ts'

/** A greedy evaluation made during training. */
export interface TrainEvaluation {
  readonly episode: number
  readonly step: number
  readonly meanReturn: number
  readonly stdReturn: number
}

/** The state of a training run. */
export interface TrainState<G, S, O> {
  readonly agent: G
  readonly envState: S
  readonly observation: O
  /** Episodes finished so far. */
  readonly episode: number
  /** Steps taken in the current episode. */
  readonly t: number
  /** Environment steps taken in total. */
  readonly totalSteps: number
  readonly episodeReturn: number
  readonly returns: readonly number[]
  readonly lengths: readonly number[]
  /** The total step count at which each episode (including the current one) started. */
  readonly episodeStarts: readonly number[]
  readonly evaluations: readonly TrainEvaluation[]
  /** Snapshots at total steps 0, 1, 2, 4, 8, ... (doubling spacing), for {@link replayEpisode}. */
  readonly checkpoints: readonly TrainCheckpoint<G, S, O>[]
}

/** A snapshot of a training run (its state without the checkpoint list). */
export interface TrainCheckpoint<G, S, O> {
  readonly step: number
  readonly state: Omit<TrainState<G, S, O>, 'checkpoints'>
}

/** Options of {@link trainingAlgorithm} and {@link trainAgent}. */
export interface TrainOptions {
  /** Stop after this many episodes (default: run until the step budget). */
  readonly episodes?: number
  /** Evaluate the greedy policy every this many episodes (default never). */
  readonly evalEvery?: number
  /** Episodes per greedy evaluation (default 5). */
  readonly evalEpisodes?: number
  /** A separate environment for evaluation (default the training environment). */
  readonly evalEnv?: Env<unknown, unknown, unknown>
  /** Keep doubling-spaced checkpoints for replay (default true). */
  readonly checkpoints?: boolean
  /**
   * Which parts of each transition to record, by name or `'all'` (default none): what the agent saw and what it did (see
   * {@link trainingTransitionChannels}). They are messages, so a policy of the caller's keeps them only if it keeps
   * messages.
   */
  readonly observables?: ChannelChoices<TrainingTransitionChannels>
}

/** What {@link trainingAlgorithm} writes of each transition, when asked (`observables`). */
export interface TrainingTransitionChannels {
  readonly 'rl/observation': Stepped<readonly unknown[]>
  readonly 'rl/action': Stepped<readonly unknown[]>
}

/**
 * The channels of a transition: the observation the action was chosen at (the state as the agent saw it) and the action,
 * each at the step of its reward.
 *
 * @index table Typed channels of the training transition: observation and action.
 * @example
 * ```ts
 * import { make, policyAgent, trainAgent } from 'omai-engine/rl'
 * import { cartPole } from 'omai-engine/environments'
 * const trained = trainAgent(make(cartPole), policyAgent(() => 1), { maxSteps: 3, observables: { 'rl/action': true } })
 * trained.observed['rl/action'].values // => [1, 1, 1]
 * ```
 */
export const trainingTransitionChannels: ChannelTable<TrainingTransitionChannels> = {
  'rl/observation': stepChannel(
    'the observation the action was chosen at: the state as the agent saw it',
    valueTypes.json(),
  ),
  'rl/action': stepChannel('the action taken', valueTypes.json()),
}

/** The transition channels switched on, by name. */
const transitionsOf = (options: TrainOptions, who: string): readonly (keyof TrainingTransitionChannels)[] =>
  Object.keys(channelLogs(trainingTransitionChannels, options.observables, who)) as (keyof TrainingTransitionChannels)[]

const isPowerOfTwoOrZero = (n: number): boolean => n === 0 || (n & (n - 1)) === 0

/** The fields of a state that are not histories. */
type Scalars<G, S, O> = Omit<TrainState<G, S, O>, 'returns' | 'lengths' | 'episodeStarts' | 'evaluations'>

/** The histories of a state, as journal heads (the episode lists are shared by every state of a run). */
type Heads = {
  readonly returns: Head<number>
  readonly lengths: Head<number>
  readonly episodeStarts: Head<number>
  readonly evaluations: Head<TrainEvaluation>
}

const scalarsOf = <G, S, O>(s: TrainState<G, S, O>): Scalars<G, S, O> => ({
  agent: s.agent,
  envState: s.envState,
  observation: s.observation,
  episode: s.episode,
  t: s.t,
  totalSteps: s.totalSteps,
  episodeReturn: s.episodeReturn,
  checkpoints: s.checkpoints,
})

const headsOf = (s: object): Heads => ({
  returns: headOf<number>(s, 'returns'),
  lengths: headOf<number>(s, 'lengths'),
  episodeStarts: headOf<number>(s, 'episodeStarts'),
  evaluations: headOf<TrainEvaluation>(s, 'evaluations'),
})

/** A state from its plain fields and histories: the plain lists are made when they are read, not at every episode. */
const stateOf = <G, S, O>(fields: Scalars<G, S, O>, heads: Heads): TrainState<G, S, O> =>
  withHeads<TrainState<G, S, O>>(fields, heads)

function snapshot<G, S, O>(s: TrainState<G, S, O>): TrainCheckpoint<G, S, O> {
  const { checkpoints: _c, ...rest } = s
  return { step: s.totalSteps, state: rest }
}

function initialState<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  k: Key,
  keep: boolean,
): TrainState<G, S, O> {
  const r = env.reset(foldIn(k, 1))
  const heads: Heads = {
    returns: emptyHead(),
    lengths: emptyHead(),
    episodeStarts: pushHead(emptyHead<number>(), 0),
    evaluations: emptyHead(),
  }
  const fields: Scalars<G, S, O> = {
    agent: agent.init(foldIn(k, 0)),
    envState: r.state,
    observation: r.observation,
    episode: 0,
    t: 0,
    totalSteps: 0,
    episodeReturn: 0,
    checkpoints: [],
  }
  const s = stateOf(fields, heads)
  return keep ? stateOf({ ...fields, checkpoints: [snapshot(s)] }, heads) : s
}

function trainStep<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  options: TrainOptions,
  recorded: readonly (keyof TrainingTransitionChannels)[],
  s: TrainState<G, S, O>,
  ctx: StepContext<TrainingPath>,
): TrainState<G, S, O> {
  const keep = options.checkpoints ?? true
  const step = s.totalSteps + 1
  // What the agent reports goes at the step its reward and statistics do.
  const agentLog: Pick<LogContext, 'wants' | 'log'> = ctx
  const written: Pick<LogContext, 'wants' | 'log'> =
    agent.recording === undefined
      ? agentLog
      : { wants: (path) => agentLog.wants(path), log: defaultLogContext(ctx.run, step).log }
  const action = actAndRecord(agent, s.agent, s.observation, foldIn(ctx.key, 0), written)
  // Written as messages here: `log` would take a number (a discrete action) for a metric.
  for (const name of recorded) {
    if (!ctx.run.wants('message', name)) continue
    ctx.run.message(step, name, stateToJson(name === 'rl/action' ? action : s.observation))
  }
  const r = env.step(s.envState, action, foldIn(ctx.key, 1))
  const g = learnAndRecord(
    agent,
    s.agent,
    {
      observation: s.observation,
      action,
      reward: r.reward,
      nextObservation: r.observation,
      terminated: r.terminated,
      truncated: r.truncated,
      info: r.info,
    },
    foldIn(ctx.key, 2),
    written,
  )
  if (ctx.run.wants('metric', 'reward')) ctx.run.metric(step, 'reward', r.reward)
  if (agent.stats !== undefined && ctx.run.enabled) {
    for (const [name, value] of Object.entries(agent.stats(g))) {
      if (ctx.run.wants('metric', name)) ctx.run.metric(step, name, value)
    }
  }
  const ret = s.episodeReturn + r.reward
  const heads = headsOf(s)
  let next: TrainState<G, S, O>
  if (!(r.terminated || r.truncated)) {
    next = stateOf(
      {
        agent: g,
        envState: r.state,
        observation: r.observation,
        episode: s.episode,
        t: s.t + 1,
        totalSteps: step,
        episodeReturn: ret,
        checkpoints: s.checkpoints,
      },
      heads,
    )
  } else {
    ctx.run.episode(s.episode, ret, s.t + 1, r.terminated)
    ctx.emit('rl/episode/end', { episode: s.episode, return: ret, length: s.t + 1, terminated: r.terminated })
    const episode = s.episode + 1
    let evaluations = heads.evaluations
    if (options.evalEvery !== undefined && episode % options.evalEvery === 0) {
      const evalEnv = (options.evalEnv ?? env) as Env<unknown, O, A>
      const ev = evaluatePolicy(evalEnv, agent.memoryPolicy?.(g) ?? greedyPolicyOf(agent, g), {
        episodes: options.evalEpisodes ?? 5,
        key: foldIn(ctx.key, 9),
        parent: ctx.run,
      })
      if (ctx.run.wants('metric', 'evalReturn')) ctx.run.metric(step, 'evalReturn', ev.meanReturn)
      evaluations = pushHead(evaluations, { episode, step, meanReturn: ev.meanReturn, stdReturn: ev.stdReturn })
    }
    const reset = resetAfter(env, r.state, foldIn(ctx.key, 3))
    next = stateOf(
      {
        agent: g,
        envState: reset.state,
        observation: reset.observation,
        episode,
        t: 0,
        totalSteps: step,
        episodeReturn: 0,
        checkpoints: s.checkpoints,
      },
      {
        returns: pushHead(heads.returns, ret),
        lengths: pushHead(heads.lengths, s.t + 1),
        episodeStarts: pushHead(heads.episodeStarts, step),
        evaluations,
      },
    )
  }
  if (!(keep && isPowerOfTwoOrZero(step))) return next
  return stateOf({ ...scalarsOf(next), checkpoints: [...next.checkpoints, snapshot(next)] }, headsOf(next))
}

/**
 * The last few finished episodes of a training state, read without making the whole lists of returns and lengths: the
 * cost depends on `count`, not on the number of episodes so far. Use it instead of `state.returns.slice(-count)` and
 * `state.returns.at(-1)` where a run is read every episode.
 *
 * @param state - A state of {@link trainingAlgorithm}.
 * @param count - How many of the latest episodes (fewer when fewer have finished).
 * @returns Their returns and lengths, oldest first.
 * @concept agents
 * @example
 * ```ts
 * import { make, policyAgent, recentEpisodes, trainAgent } from 'omai-engine/rl'
 * import { cartPole } from 'omai-engine/environments'
 * const trained = trainAgent(make(cartPole), policyAgent(() => 1), { episodes: 5 })
 * recentEpisodes(trained.state, 2).returns.length // => 2
 * ```
 */
export function recentEpisodes<G, S, O>(
  state: TrainState<G, S, O>,
  count: number,
): { readonly returns: number[]; readonly lengths: number[] } {
  const returns = headOf<number>(state, 'returns')
  const lengths = headOf<number>(state, 'lengths')
  return { returns: returns.journal.tail(returns.count, count), lengths: lengths.journal.tail(lengths.count, count) }
}

/**
 * The paths the training algorithm emits by path: the `rl/episode/end` event with the episode’s index, return and length (the per-step reward and the agent’s statistics are channels of its schema).
 *
 * @example
 * ```ts
 * import type { TrainingPath } from 'omai-engine/rl'
 * const path: TrainingPath = 'rl/episode/end'
 * path // => 'rl/episode/end'
 * ```
 */
export type TrainingPath = 'rl/episode/end'

/** One record of the `rl/episode/end` channel. */
export type FinishedEpisode = {
  readonly episode: number
  readonly return: number
  readonly length: number
  readonly terminated: boolean
}

/** What {@link trainingAlgorithm} writes. */
export interface TrainingChannels {
  readonly reward: RealSteps
  readonly return: RealSteps
  readonly evalReturn: RealSteps
  readonly 'rl/episode/end': Stepped<readonly FinishedEpisode[]>
}

/**
 * The channels of {@link trainingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { trainingChannels } from 'omai-engine/rl'
 * Object.keys(trainingChannels) // => ['reward', 'return', 'evalReturn', 'rl/episode/end']
 * ```
 */
export const trainingChannels: ChannelTable<TrainingChannels> = {
  reward: stepChannels.real('reward of the step'),
  return: stepChannels.real('return of the current episode so far'),
  evalReturn: stepChannels.real('mean return of the greedy policy', 'higher'),
  'rl/episode/end': stepChannel(
    'an episode ended',
    valueTypes.record({
      episode: valueTypes.integer(),
      return: valueTypes.real(),
      length: valueTypes.integer(),
      terminated: valueTypes.flag(),
    }),
  ),
}

/**
 * Training an agent in an environment as an {@link Algorithm}: one environment step per algorithm step (act, step,
 * learn), resetting between episodes. Records the reward each step, the agent's own statistics (its `metrics`: epsilon,
 * losses, TD errors), an `episode` event per episode, the greedy evaluations as child runs with an `evalReturn`
 * metric, and, by policy, a rendered frame per step. The typed channels an {@link ObservableAgent} has switched on are
 * written each step, at the step of its reward, and so are the parts of the transition asked for with `observables`. Snapshots at doubling step counts let {@link replayEpisode} rebuild any
 * episode cheaply.
 *
 * @param env - The environment (with its time limit, as from `make`).
 * @param agent - The agent.
 * @param options - Episodes, evaluation schedule, checkpoints and the transition channels.
 * @returns The algorithm.
 * @concept agents
 * @index algorithm The RL training loop: act, step, learn, evaluate.
 * @example
 * ```ts
 * import { make, policyAgent, trainingAlgorithm } from 'omai-engine/rl'
 * import { cartPole } from 'omai-engine/environments'
 * trainingAlgorithm(make(cartPole), policyAgent(() => 1)).name // => 'train:policy'
 * ```
 */
export function trainingAlgorithm<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  options: TrainOptions = {},
): Algorithm<TrainState<G, S, O>, keyof TrainingChannels> {
  const schema = channels({
    metrics: {
      reward: { description: trainingChannels.reward.description },
      return: { description: trainingChannels.return.description },
      ...(options.evalEvery === undefined
        ? {}
        : { evalReturn: { description: trainingChannels.evalReturn.description, direction: 'higher' as const } }),
      ...(agent.metrics ?? {}),
    },
    messages: {
      'rl/episode/end': {
        description: trainingChannels['rl/episode/end'].description,
        payload: {
          episode: 'its index',
          return: 'its return',
          length: 'its steps',
          terminated: 'whether the environment ended it, and not the time limit',
        },
      },
    },
    episodes: true,
    frames: true,
  })
  const recorded = transitionsOf(options, 'trainingAlgorithm')
  const sources = Object.fromEntries(
    Object.entries(channelSources(trainingTransitionChannels)).filter(([name]) =>
      (recorded as readonly string[]).includes(name),
    ),
  )
  const reported = agent.recording === undefined ? schema : withContract(schema, agent.recording.sources)
  return {
    name: `train:${agent.name}`,
    config: {
      env: env.spec.id,
      agent: agent.config,
      episodes: options.episodes ?? null,
      evalEvery: options.evalEvery ?? null,
    } as Json,
    schema: recorded.length === 0 ? reported : withContract(reported, sources),
    init: (k) => initialState(env, agent, k, options.checkpoints ?? true),
    step: (s, ctx) => trainStep(env, agent, options, recorded, s, ctx),
    done: (s) =>
      divergedReturn(s) ?? (options.episodes !== undefined && s.episode >= options.episodes ? 'completed' : undefined),
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'a return is not a number'
      return options.episodes !== undefined && s.episode >= options.episodes
        ? `all ${options.episodes} episodes are done`
        : undefined
    },
    // Checkpoints drop the in-state snapshot list: a seekable tape makes it redundant.
    serialise: (s) => stateToJson({ ...s, checkpoints: [] }),
    deserialise: (j) => stateFromJson(j) as TrainState<G, S, O>,
    observe: (s) => ({ metrics: { return: s.episodeReturn }, frame: env.render(s.envState) as unknown as Json }),
  }
}

/** Result of {@link trainAgent}. */
export interface TrainResult<G, S, O> {
  /** The trained agent state. */
  readonly agent: G
  readonly returns: readonly number[]
  readonly lengths: readonly number[]
  readonly evaluations: readonly TrainEvaluation[]
  readonly episodes: number
  readonly steps: number
  readonly status: string
  readonly runId: string
  /** The final training state (with its checkpoints). */
  readonly state: TrainState<G, S, O>
  /** The root key of the run, for {@link replayEpisode}. */
  readonly key: Key
}

/**
 * Train an agent for a number of episodes or environment steps (the stable-baselines3 `learn` loop), traced. For an
 * {@link ObservableAgent}, or with `observables`, the result has `observed`: the channels switched on, a series each.
 *
 * @param env - The environment (with its time limit).
 * @param agent - The agent.
 * @param options - Episodes or a step budget (`maxSteps`, default 100000), evaluation, checkpoints, the transition
 *   channels (`observables`), and the run options (key, seed, tracer, policy).
 * @returns The trained agent state, returns per episode, evaluations and the final state.
 * @throws OmaiError with code `value` when neither `episodes` nor `maxSteps` is given, and for a channel name the
 *   transition does not have.
 * @concept agents
 * @index function Train an agent in an environment, with periodic evaluation.
 * @example
 * ```ts
 * import { make, policyAgent, trainAgent } from 'omai-engine/rl'
 * import { cartPole } from 'omai-engine/environments'
 * trainAgent(make(cartPole), policyAgent(() => 1), { episodes: 2 }).returns.length // => 2
 * ```
 */
export function trainAgent<
  G,
  S,
  O,
  A,
  L,
  Q,
  LC,
  QC,
  const T extends ChannelChoices<TrainingTransitionChannels> = NoAgentChannels,
>(
  env: Env<S, O, A>,
  agent: ObservableAgent<G, O, A, L, Q, LC, QC>,
  options?: TrainOptions &
    Partial<RunOptions> & { readonly observables?: WrittenChoices<T, TrainingTransitionChannels> },
): TrainResult<G, S, O> & {
  readonly observed: AgentObserved<L, Q, LC, QC> & Chosen<TrainingTransitionChannels, T>
}
export function trainAgent<G, S, O, A, const T extends ChannelChoices<TrainingTransitionChannels>>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  options: TrainOptions & Partial<RunOptions> & { readonly observables: WrittenChoices<T, TrainingTransitionChannels> },
): TrainResult<G, S, O> & { readonly observed: Chosen<TrainingTransitionChannels, T> }
export function trainAgent<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  options?: TrainOptions & Partial<RunOptions>,
): TrainResult<G, S, O>
export function trainAgent<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  options: TrainOptions & Partial<RunOptions> = {},
): TrainResult<G, S, O> & { readonly observed?: Readonly<Record<string, unknown>> } {
  const { episodes, evalEvery, evalEpisodes, evalEnv, checkpoints, observables, maxSteps, ...run } = options
  if (episodes === undefined && maxSteps === undefined) {
    throw new OmaiError('value', 'trainAgent: give episodes or maxSteps')
  }
  const key = run.key ?? makeKey(run.seed ?? 0)
  const chosen = channelLogs(trainingTransitionChannels, observables, 'trainAgent')
  const alg = trainingAlgorithm(env, agent, {
    ...(episodes === undefined ? {} : { episodes }),
    ...(evalEvery === undefined ? {} : { evalEvery }),
    ...(evalEpisodes === undefined ? {} : { evalEpisodes }),
    ...(evalEnv === undefined ? {} : { evalEnv }),
    ...(checkpoints === undefined ? {} : { checkpoints }),
    ...(observables === undefined ? {} : { observables }),
  })
  const settings = { ...run, key, maxSteps: maxSteps ?? 100_000_000 }
  const { recording } = agent
  const asked = Object.keys(chosen).length > 0
  const result =
    recording === undefined && !asked
      ? { ...runAlgorithm(alg, settings), observed: {} }
      : recordedRun(
          alg,
          { ...recording?.table, ...trainingTransitionChannels },
          { ...recording?.logs, ...chosen },
          settings,
        )
  const s = result.state
  return {
    // An observable agent with nothing switched on has an empty record of it, as its type says.
    ...('withObservables' in agent || observables !== undefined ? { observed: result.observed } : {}),
    agent: s.agent,
    returns: s.returns,
    lengths: s.lengths,
    evaluations: s.evaluations,
    episodes: s.episode,
    steps: s.totalSteps,
    status: result.status,
    runId: result.runId,
    state: s,
    key,
  }
}

/**
 * Rebuild any episode of a training run, with its rendered frames, by deterministic replay from the nearest earlier
 * checkpoint: every key of a training step is derived from the run key and the step number, so re-running the steps
 * reproduces the actions, states and agent updates exactly.
 *
 * @param env - The training environment.
 * @param agent - The agent.
 * @param result - The result of {@link trainAgent} (or anything with its final `state` and `key`).
 * @param episode - The episode index (0-based).
 * @returns The episode with states, observations, actions, rewards and frames.
 * @throws OmaiError with code `value` when the episode was not finished in the run.
 * @concept agents
 * @example
 * ```ts
 * import { make, policyAgent, replayEpisode, trainAgent } from 'omai-engine/rl'
 * import { cartPole } from 'omai-engine/environments'
 * const env = make(cartPole)
 * const agent = policyAgent(() => 1)
 * const result = trainAgent(env, agent, { episodes: 3 })
 * replayEpisode(env, agent, result, 2).return === result.returns[2] // => true
 * ```
 */
export function replayEpisode<G, S, O, A>(
  env: Env<S, O, A>,
  agent: Agent<G, O, A>,
  result: Pick<TrainResult<G, S, O>, 'state' | 'key'>,
  episode: number,
): Episode<S, O, A> & { readonly frames: readonly Scene[] } {
  const final = result.state
  const start = final.episodeStarts[episode]
  if (start === undefined || episode >= final.episode) {
    throw new OmaiError('value', `replayEpisode: episode ${episode} did not finish in this run`)
  }
  let cp: TrainCheckpoint<G, S, O> | undefined
  for (const c of final.checkpoints) if (c.step <= start) cp = c
  let s: TrainState<G, S, O> =
    cp === undefined ? initialState(env, agent, foldIn(result.key, 0), false) : { ...cp.state, checkpoints: [] }
  const stepsKey = foldIn(result.key, 1)
  const run = startRun(nullTracer, { name: 'replay', seed: null, config: {} })
  // Evaluations never change the agent or the environment, so the replay skips them.
  const quiet: TrainOptions = { checkpoints: false }
  const step = (state: TrainState<G, S, O>): TrainState<G, S, O> =>
    trainStep(env, agent, quiet, [], state, stepContext(state.totalSteps, foldIn(stepsKey, state.totalSteps), run))
  while (s.totalSteps < start) s = step(s)
  const observations: O[] = [s.observation]
  const states: S[] = [s.envState]
  const frames: Scene[] = [env.render(s.envState)]
  const actions: A[] = []
  const rewards: number[] = []
  const infos: Readonly<Record<string, Json>>[] = []
  let terminated = false
  let truncated = false
  for (;;) {
    const ctxKey = foldIn(stepsKey, s.totalSteps)
    const action = agent.act(s.agent, s.observation, foldIn(ctxKey, 0))
    const r = env.step(s.envState, action, foldIn(ctxKey, 1))
    actions.push(action)
    rewards.push(r.reward)
    infos.push(r.info)
    observations.push(r.observation)
    states.push(r.state)
    frames.push(env.render(r.state))
    if (r.terminated || r.truncated) {
      terminated = r.terminated
      truncated = r.truncated
      break
    }
    s = step(s)
  }
  let ret = 0
  for (const x of rewards) ret += x
  return {
    observations,
    states,
    actions,
    rewards,
    infos,
    return: ret,
    length: actions.length,
    terminated,
    truncated,
    frames,
  }
}
