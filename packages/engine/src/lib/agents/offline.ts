/**
 * Offline (batch) reinforcement learning: learning from a fixed dataset of transitions collected by some behaviour
 * policy, without interacting with the environment. Collecting a dataset and splitting it into episodes, the
 * `OfflineLearner` contract (pure functions over a state, updated on minibatches), `offlineAlgorithm` and
 * `trainOffline` to run a learner as a traced algorithm, `offlineAgent` to evaluate the result like any other agent
 * (with typed act channels for a learner that can tell what lies behind its action), and behaviour cloning as the
 * simplest learner.
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { crossEntropy, gaussianNll, mse } from '../losses/index.ts'
import type { ParamTree } from '../optim/index.ts'
import { foldIn, type Key, normal, randint } from '../random/index.ts'
import {
  type Agent,
  categoricalPolicy,
  type Env,
  type NoAgentChannels,
  type ObservableAgent,
  observableAgent,
  type PerStep,
  type Policy,
  runEpisode,
  type Transition,
} from '../rl/index.ts'
import { exp, mul, toFlat, type Value } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type MetricChannel,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  type Step,
  type Steps,
  stepChannels,
  type Written,
} from '../trace/index.ts'
import {
  gradientNormMetric,
  gradientStepWithTerms,
  optimiserOf,
  rowsTensor,
  type Spaces,
  vectorTensor,
} from './_common.ts'
import {
  clipToBox,
  network,
  type OfflinePolicyActChannels,
  type OfflineSpaces,
  offlineBatch,
  offlinePolicyActChannels,
  offlinePolicyBehind,
  offlineSpaces,
  squashToBox,
} from './_offline.ts'

export type { OfflinePolicyActChannels } from './_offline.ts'

// ------------------------------------------------------------------------------------------------- datasets

/** A fixed dataset of transitions (in collection order, so episodes can be recovered). */
export type TransitionDataset<O, A> = readonly Transition<O, A>[]

/** Options of {@link collectDataset}. */
export interface CollectOptions {
  /** Collect this many whole episodes (default 100 unless `steps` is given). */
  readonly episodes?: number
  /** Collect whole episodes until at least this many transitions. */
  readonly steps?: number
  /** The key (default from `seed`, default 0). */
  readonly key?: Key
  readonly seed?: number
}

/**
 * Collect a dataset of whole episodes with a behaviour policy (an expert, a noisy expert, a random policy or a
 * trained agent's policy): episode `i` runs with `foldIn(key, i)`, as {@link runEpisode} does.
 *
 * @param env - The environment (with its time limit, as from `make`).
 * @param policy - The behaviour policy.
 * @param options - How many episodes or steps, and the key or seed.
 * @returns The transitions, episode after episode.
 * @concept offline-rl
 * @example
 * ```ts
 * import { collectDataset } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { make } from 'omai-engine/rl'
 * const data = collectDataset(make(cartPole), () => 1, { episodes: 2 })
 * data.filter((t) => t.terminated).length // => 2
 * ```
 */
export function collectDataset<S, O, A>(
  env: Env<S, O, A>,
  policy: Policy<O, A>,
  options: CollectOptions = {},
): Transition<O, A>[] {
  const key = resolveKey(options, 'collectDataset')
  const episodes = options.episodes ?? (options.steps === undefined ? 100 : Infinity)
  const steps = options.steps ?? Infinity
  const out: Transition<O, A>[] = []
  for (let i = 0; i < episodes && out.length < steps; i++) {
    const ep = runEpisode(env, policy, foldIn(key, i))
    for (let t = 0; t < ep.length; t++) {
      const last = t === ep.length - 1
      out.push({
        observation: ep.observations[t] as O,
        action: ep.actions[t] as A,
        reward: ep.rewards[t] ?? 0,
        nextObservation: ep.observations[t + 1] as O,
        terminated: last && ep.terminated,
        truncated: last && ep.truncated,
        info: ep.infos[t] ?? {},
      })
    }
  }
  return out
}

/**
 * Split a dataset into its episodes (at terminated or truncated transitions; a trailing unfinished episode is kept).
 *
 * @param dataset - The dataset, in collection order.
 * @returns The episodes.
 * @concept offline-rl
 * @example
 * ```ts
 * import { datasetEpisodes } from 'omai-engine/agents'
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * datasetEpisodes([t, { ...t, terminated: true }, t]).map((e) => e.length) // => [2, 1]
 * ```
 */
export function datasetEpisodes<O, A>(dataset: TransitionDataset<O, A>): Transition<O, A>[][] {
  const out: Transition<O, A>[][] = []
  let current: Transition<O, A>[] = []
  for (const t of dataset) {
    current.push(t)
    if (t.terminated || t.truncated) {
      out.push(current)
      current = []
    }
  }
  if (current.length > 0) out.push(current)
  return out
}

// ----------------------------------------------------------------------------------------- the offline runner

/**
 * An offline method as pure functions over its state: `init` sees the dataset (for normalisation statistics),
 * `update` takes one gradient step (or several coupled ones) on a minibatch, `greedy` is the learned policy.
 *
 * @concept offline-rl
 */
export interface OfflineLearner<G, O, A> {
  readonly name: string
  readonly config: Json
  readonly metrics: Readonly<Record<string, MetricChannel>>
  init(key: Key, dataset: TransitionDataset<O, A>): G
  update(state: G, batch: readonly Transition<O, A>[], key: Key): G
  stats(state: G): Readonly<Record<string, number>>
  greedy(state: G, observation: O): A
  /** A stochastic action (default the greedy one). */
  act?(state: G, observation: O, key: Key): A
}

/**
 * An offline learner that can tell what lies behind its action: its act channels, and a step for each. `behind` reads
 * the state and the observation and draws nothing. {@link offlineAgent} gives such a learner typed channels.
 *
 * @concept offline-rl
 */
export interface ObservableOfflineLearner<G, O, A, Q> extends OfflineLearner<G, O, A> {
  /** Named `act/...`. */
  readonly channels: ChannelTable<Q>
  behind(state: G, observation: O, step: Steps): { readonly [N in keyof Q]: Step<Written<Q[N]>> }
}

/** Options of {@link offlineAlgorithm} and {@link trainOffline}. */
export interface OfflineOptions {
  /** Gradient steps (default 1000). */
  readonly steps?: number
  /** Minibatch size, sampled uniformly with replacement (default 64). */
  readonly batchSize?: number
}

/** What a one-call offline fit hands to its run and not to its learner: the schedule and the run's own options. */
const RUN_KEYS: readonly string[] = [
  'steps',
  'batchSize',
  'seed',
  'tracer',
  'policy',
  'runId',
  'parent',
  'start',
  'conclude',
]

/**
 * The learner's part of a one-call offline fit's options: all but the schedule (`steps`, `batchSize`) and the run's
 * options, which `trainOffline` takes (the key is both the learner's and the run's).
 *
 * @param options - The options of the one-call fit.
 * @returns The options the learner takes.
 */
export function learnerOptionsOf<T extends object>(options: T): T {
  return Object.fromEntries(Object.entries(options).filter(([k]) => !RUN_KEYS.includes(k))) as T
}

/** The state of {@link offlineAlgorithm}. */
export interface OfflineState<G> {
  readonly learner: G
  readonly step: number
}

/** What {@link offlineAlgorithm} writes. */
export interface OfflineChannels {
  readonly loss: RealSteps
  readonly gradientNorm: RealSteps
  readonly tdLoss: RealSteps
  readonly regulariser: RealSteps
  readonly qValue: RealSteps
  readonly valueLoss: RealSteps
  readonly criticLoss: RealSteps
  readonly actorLoss: RealSteps
  readonly advantage: RealSteps
  readonly lambda: RealSteps
}

/**
 * The channels of {@link offlineAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { offlineChannels } from 'omai-engine/agents'
 * Object.keys(offlineChannels).length // => 10
 * ```
 */
export const offlineChannels: ChannelTable<OfflineChannels> = {
  loss: stepChannels.real('imitation loss of the last minibatch', 'lower'),
  gradientNorm: stepChannels.real('global norm of the gradient of the last minibatch', 'lower'),
  tdLoss: stepChannels.real('Huber TD loss', 'lower'),
  regulariser: stepChannels.real('logsumexp Q(s, .) - Q(s, a) on the data'),
  qValue: stepChannels.real('mean Q value of the data actions'),
  valueLoss: stepChannels.real('expectile loss of V', 'lower'),
  criticLoss: stepChannels.real('TD loss of the twin critics', 'lower'),
  actorLoss: stepChannels.real('advantage-weighted negative log-likelihood'),
  advantage: stepChannels.real('mean advantage Q(s, a) - V(s) on the data'),
  lambda: stepChannels.real('normalised Q weight alpha / mean |Q|'),
}

/**
 * An offline learner as an {@link Algorithm}: each step samples a minibatch of the dataset and updates the learner,
 * recording the learner's statistics.
 *
 * @param learner - The learner.
 * @param dataset - The dataset.
 * @param options - Steps and batch size.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for an empty dataset.
 * @concept offline-rl
 * @index algorithm Run an offline learner as an algorithm.
 * @example
 * ```ts
 * import { behaviourCloningLearner, offlineAlgorithm } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const t = { observation: [0, 0, 0, 0], action: 1, reward: 1, nextObservation: [0, 0, 0, 0], terminated: false, truncated: false }
 * offlineAlgorithm(behaviourCloningLearner(cartPole.create()), [t]).name // => 'behaviourCloning'
 * ```
 */
export function offlineAlgorithm<G, O, A>(
  learner: OfflineLearner<G, O, A>,
  dataset: TransitionDataset<O, A>,
  options: OfflineOptions = {},
): Algorithm<OfflineState<G>, keyof OfflineChannels> {
  if (dataset.length === 0) throw new OmaiError('value', `${learner.name}: the dataset is empty`)
  const steps = options.steps ?? 1000
  const batchSize = options.batchSize ?? 64
  return {
    name: learner.name,
    config: { ...(learner.config as Record<string, Json>), steps, batchSize, transitions: dataset.length } as Json,
    schema: channels({ metrics: learner.metrics }),
    init: (k) => ({ learner: learner.init(k, dataset), step: 0 }),
    step: (s, ctx) => {
      const idx = randint(foldIn(ctx.key, 0), [batchSize], 0, dataset.length).data
      const batch = Array.from(idx, (i) => dataset[i] as Transition<O, A>)
      return { learner: learner.update(s.learner, batch, foldIn(ctx.key, 1)), step: s.step + 1 }
    },
    // Before the first minibatch the statistics are the zeros of the start, not values.
    done: (s) =>
      (s.step === 0 ? undefined : divergedIfNotFinite(...Object.values(learner.stats(s.learner)))) ??
      (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'a statistic of the learner is not finite'
      return status === 'completed' ? `all ${steps} minibatches are done` : undefined
    },
    observe: (s): ObservationOf<OfflineChannels> => (s.step === 0 ? {} : { metrics: learner.stats(s.learner) }),
  }
}

/**
 * An offline learner's trained state seen as an {@link Agent}: `init` returns the trained state, `act` and `greedy`
 * are the learned policy, and `learn` ignores online transitions, so the result works with `evaluatePolicy`,
 * `greedyPolicyOf`, `compareAgents` and `trainAgent`.
 *
 * Nothing is learnt, so there are no learn channels. A learner that says what lies behind its action
 * ({@link ObservableOfflineLearner}, as every learner of this library does) gives the agent its typed act channels.
 *
 * @param learner - The learner.
 * @param trained - Its trained state.
 * @returns The agent.
 * @concept offline-rl
 * @index agent Run an offline-trained learner as an agent.
 * @example
 * ```ts
 * import { behaviourCloningLearner, offlineAgent } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const learner = behaviourCloningLearner(cartPole.create(), { hidden: [4] })
 * offlineAgent(learner, learner.init(key(0), [])).name // => 'behaviourCloning'
 * ```
 */
export function offlineAgent<G, O, A, Q extends PerStep<Q>>(
  learner: ObservableOfflineLearner<G, O, A, Q>,
  trained: G,
): ObservableAgent<G, O, A, NoAgentChannels, Q>
export function offlineAgent<G, O, A>(learner: OfflineLearner<G, O, A>, trained: G): Agent<G, O, A>
export function offlineAgent<G, O, A, Q extends PerStep<Q>>(
  learner: OfflineLearner<G, O, A> | ObservableOfflineLearner<G, O, A, Q>,
  trained: G,
): Agent<G, O, A> {
  const act = (s: G, o: O, k: Key): A => (learner.act === undefined ? learner.greedy(s, o) : learner.act(s, o, k))
  const rest: Omit<Agent<G, O, A>, 'act'> = {
    name: learner.name,
    config: learner.config,
    metrics: learner.metrics,
    init: () => trained,
    learn: (s) => s,
    greedy: (s, o) => learner.greedy(s, o),
    stats: (s) => learner.stats(s),
  }
  if (!('behind' in learner)) return { ...rest, act }
  return observableAgent<G, O, A, NoAgentChannels, Q>({
    ...rest,
    channels: { learn: {}, act: learner.channels },
    decide: (s, o, k, step) => ({
      action: step('action', () => act(s, o, k)),
      channels: learner.behind(s, o, step),
    }),
    report: () => ({}),
  })
}

/** The outcome of {@link trainOffline}. */
export interface OfflineResult<G, O, A> {
  readonly state: G
  /** The trained state as an agent. */
  readonly agent: Agent<G, O, A>
  /** The greedy policy. */
  readonly policy: Policy<O, A>
  readonly steps: number
}

/** The outcome of {@link trainOffline} for a learner with typed channels: its agent has them. */
export interface ObservableOfflineResult<G, O, A, Q> extends OfflineResult<G, O, A> {
  readonly agent: ObservableAgent<G, O, A, NoAgentChannels, Q>
}

/**
 * Train an offline learner on a dataset and return its state, agent view and greedy policy.
 *
 * @param learner - The learner.
 * @param dataset - The dataset.
 * @param options - Steps, batch size and the run options (seed or key, tracer, trace policy).
 * @returns The result.
 * @concept offline-rl
 * @example
 * ```ts
 * import { behaviourCloningLearner, trainOffline } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const t = { observation: [0, 0, 0, 0], action: 1, reward: 1, nextObservation: [0, 0, 0, 0], terminated: false, truncated: false }
 * trainOffline(behaviourCloningLearner(cartPole.create(), { hidden: [4] }), [t], { steps: 20 }).policy([0, 0, 0, 0], key(0)) // => 1
 * ```
 */
export function trainOffline<G, O, A, Q extends PerStep<Q>>(
  learner: ObservableOfflineLearner<G, O, A, Q>,
  dataset: TransitionDataset<O, A>,
  options?: OfflineOptions & Partial<Omit<RunOptions, 'maxSteps'>>,
): ObservableOfflineResult<G, O, A, Q>
export function trainOffline<G, O, A>(
  learner: OfflineLearner<G, O, A>,
  dataset: TransitionDataset<O, A>,
  options?: OfflineOptions & Partial<Omit<RunOptions, 'maxSteps'>>,
): OfflineResult<G, O, A>
export function trainOffline<G, O, A>(
  learner: OfflineLearner<G, O, A>,
  dataset: TransitionDataset<O, A>,
  options: OfflineOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): OfflineResult<G, O, A> {
  const { steps, batchSize, ...run } = options
  const algo = offlineAlgorithm(learner, dataset, {
    ...(steps === undefined ? {} : { steps }),
    ...(batchSize === undefined ? {} : { batchSize }),
  })
  const result = runAlgorithm(algo, { ...run, maxSteps: (steps ?? 1000) + 1 })
  const state = result.state.learner
  return {
    state,
    agent: offlineAgent(learner, state),
    policy: (o) => learner.greedy(state, o),
    steps: result.state.step,
  }
}

// ------------------------------------------------------------------------------------- behaviour cloning

/** Options shared by the offline learners. */
export interface OfflineNetOptions {
  /** Hidden widths (default `[64, 64]`). */
  readonly hidden?: readonly number[]
  readonly learningRate?: number
  readonly maxGradNorm?: number
  /** The initialisation key (default key(0)). */
  readonly key?: Key
}

/** Options of {@link behaviourCloning}. */
export interface BehaviourCloningOptions extends OfflineNetOptions {
  /**
   * The likelihood for box actions: `'mse'` (a deterministic policy, the default) or `'gaussian'` (a Gaussian with a
   * learned state-independent standard deviation, fitted by maximum likelihood). Discrete actions use cross-entropy.
   */
  readonly loss?: 'mse' | 'gaussian'
}

/** The state of a behaviour-cloning learner. */
export interface BehaviourCloningState {
  readonly params: ParamTree
  readonly optState: unknown
  readonly loss: number
  readonly gradientNorm: number
  readonly updates: number
}

function policyNet(sp: OfflineSpaces, hidden: readonly number[], key: Key) {
  return network([sp.obsSize, ...hidden, sp.actionSize], key)
}

/**
 * Behaviour cloning: supervised learning of the behaviour policy from the dataset's (observation, action) pairs,
 * by cross-entropy for discrete actions and by squared error (a deterministic policy squashed into the action box) or
 * Gaussian maximum likelihood for continuous ones. Discrete agents act by sampling their softmax policy (greedy:
 * the most likely action); Gaussian agents sample (greedy: the mean).
 *
 * @param env - The environment's spaces.
 * @param options - Network, optimiser and the continuous likelihood.
 * @returns The learner.
 * @concept offline-rl
 * @example
 * ```ts
 * import { behaviourCloningLearner } from 'omai-engine/agents'
 * import { pendulum } from 'omai-engine/environments'
 * behaviourCloningLearner(pendulum.create(), { loss: 'gaussian' }).config // => { hidden: [64, 64], loss: 'gaussian' }
 * ```
 */
export function behaviourCloningLearner<O, A>(
  env: Spaces,
  options: BehaviourCloningOptions = {},
): ObservableOfflineLearner<BehaviourCloningState, O, A, OfflinePolicyActChannels> {
  checkOptions('behaviourCloningLearner', options, {
    loss: ['gaussian', 'mse'],
    hidden: 'any',
    learningRate: 'number',
    maxGradNorm: 'number',
    key: 'any',
  })
  const sp = offlineSpaces(env)
  const hidden = options.hidden ?? [64, 64]
  const kind = sp.discrete ? 'crossEntropy' : (options.loss ?? 'mse')
  const net = policyNet(sp, hidden, resolveKey(options, 'behaviourCloningLearner'))
  const opt = optimiserOf(options, 1e-3)
  const init: ParamTree =
    kind === 'gaussian'
      ? { net: net.params, logStd: vectorTensor(new Array<number>(sp.actionSize).fill(0)) }
      : { net: net.params }
  const head = (p: ParamTree, x: Value): Value => {
    const u = net.apply((p as { net: ParamTree }).net, x)
    return sp.discrete ? u : squashToBox(sp, u)
  }
  const out = (s: BehaviourCloningState, o: O): Value => head(s.params, rowsTensor([sp.features(o)], sp.obsSize))
  const toAction = (v: Value): A => (sp.discrete ? (argmaxOf(toFlat(v)) as A) : (clipToBox(sp, toFlat(v)) as A))
  return {
    name: 'behaviourCloning',
    config: { hidden: [...hidden], ...(sp.discrete ? {} : { loss: kind }) },
    channels: offlinePolicyActChannels,
    behind: (s, o, step) =>
      offlinePolicyBehind(
        sp,
        step,
        () => out(s, o),
        kind === 'gaussian' ? (s.params as { logStd: Value }).logStd : undefined,
      ),
    metrics: {
      loss: { description: 'imitation loss of the last minibatch', direction: 'lower', quantity: 'objective' },
      gradientNorm: gradientNormMetric,
    },
    init: () => ({ params: init, optState: opt.init(init), loss: 0, gradientNorm: 0, updates: 0 }),
    update: (s, batch) => {
      const b = offlineBatch(sp, batch)
      const loss = (p: ParamTree): readonly [Value, Value] => {
        const y = head(p, b.obs)
        let l: Value
        if (kind === 'crossEntropy') l = crossEntropy(y, b.labels)
        else if (kind === 'mse') l = mse(y, b.actions)
        else {
          const logStd = (p as { logStd: Value }).logStd
          l = mul(gaussianNll(y, b.actions, exp(mul(logStd, 2)), { full: true }), sp.actionSize)
        }
        return [l, l]
      }
      const step = gradientStepWithTerms(loss, s.params, opt, s.optState)
      const { gradientNorm } = step
      return { params: step.params, optState: step.optState, loss: step.loss, gradientNorm, updates: s.updates + 1 }
    },
    stats: (s) => ({ loss: s.loss, gradientNorm: s.gradientNorm }),
    greedy: (s, o) => toAction(out(s, o)),
    act: (s, o, k) => {
      const y = out(s, o)
      if (sp.discrete) return toFlat(categoricalPolicy(y).sample(k))[0] as A
      if (kind !== 'gaussian') return toAction(y)
      const std = toFlat(exp((s.params as { logStd: Value }).logStd))
      const noise = toFlat(normal(k, [sp.actionSize]))
      return clipToBox(
        sp,
        toFlat(y).map((m, i) => m + (std[i] ?? 0) * (noise[i] ?? 0)),
      ) as A
    },
  }
}

/**
 * Behaviour cloning trained on a dataset ({@link behaviourCloningLearner} run by {@link trainOffline}).
 *
 * @param env - The environment's spaces.
 * @param dataset - The dataset.
 * @param options - The learner's options, steps, batch size and run options.
 * @returns The trained state, agent and policy.
 * @concept offline-rl
 * @example
 * ```ts
 * import { behaviourCloning } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const t = { observation: [0, 0, 0, 0], action: 0, reward: 1, nextObservation: [0, 0, 0, 0], terminated: false, truncated: false }
 * behaviourCloning(cartPole.create(), [t], { hidden: [4], steps: 50, learningRate: 0.05 }).policy([0, 0, 0, 0], key(0)) // => 0
 * ```
 */
export function behaviourCloning<O, A>(
  env: Spaces,
  dataset: TransitionDataset<O, A>,
  options: BehaviourCloningOptions & OfflineOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): ObservableOfflineResult<BehaviourCloningState, O, A, OfflinePolicyActChannels> {
  return trainOffline(behaviourCloningLearner<O, A>(env, learnerOptionsOf(options)), dataset, options)
}
