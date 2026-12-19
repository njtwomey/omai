/**
 * Multi-armed bandit agents: learners that repeatedly pick one of several arms with unknown reward distributions and
 * must balance trying arms against exploiting the best so far. Epsilon-greedy, UCB1, KL-UCB, Thompson sampling for
 * Bernoulli and Gaussian arms, the Gittins index policy, EXP3 for adversarial rewards and the gradient bandit, the contextual linear bandits
 * `linUcb` and `linearThompson`, and `runBandit`, which runs an agent and measures its cumulative regret against the
 * environment's oracle. Every agent has typed, opt-in channels (`observableAgent`): the statistics, estimates and
 * posteriors each pull leaves, and the values, bounds, samples or probabilities behind each choice.
 */

import { argmaxOf, type Json, maxOf, OmaiError } from '../base/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { cholesky, choSolve, ddot, dnrm2, solveTriangular } from '../numerics/linalg/index.ts'
import { categorical, foldIn, gammaVariates, type Key, normal } from '../random/index.ts'
import { gittinsIndices } from '../rl/gittins.ts'
import {
  type Agent,
  type AgentObserved,
  actAndRecord,
  type BanditFamily,
  boltzmannProbabilities,
  type Env,
  epsilonGreedyProbabilities,
  isBandit,
  klUcbIndex,
  type LearnReport,
  learnAndRecord,
  type ObservableAgent,
  observableAgent,
  ucb1Index,
} from '../rl/index.ts'
import { emptyHead, headOf, pushHead, withHeads } from '../rl/journal.ts'
import { dict, flatDim, type OptionTable, optionTable, real, type Space } from '../space/index.ts'
import { add, cast, div, fromStorage, fromVector, stack, type Tensor, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  type RealSteps,
  recordedRun,
  runAlgorithm,
  scalar,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  tensor,
  withContract,
} from '../trace/index.ts'
import { argmaxRandom, type Rate, randomIndex, rateAt, unit } from './_tabular.ts'

// ------------------------------------------------------------------------------------------------ shared machinery

/** What a bandit agent needs from an environment: its (discrete) action space, the arms. */
export interface BanditSpaces {
  readonly observationSpace?: Space
  readonly actionSpace: Space
}

/** The state every context-free bandit agent keeps: pulls, sample means and spreads of each arm. */
export interface BanditState {
  /** Pulls of each arm. */
  readonly counts: Float64Array
  /** Sample mean reward of each arm. */
  readonly means: Float64Array
  /** Sum of squared deviations from the mean of each arm (Welford), for variance estimates. */
  readonly m2: Float64Array
  /** Pulls so far. */
  readonly t: number
  readonly totalReward: number
}

const arms = (env: BanditSpaces, name: string): number => {
  if (env.actionSpace.kind !== 'discrete') throw new OmaiError('value', `${name}: needs discrete arms`)
  return env.actionSpace.n
}

function emptyBandit(k: number): BanditState {
  return { counts: new Float64Array(k), means: new Float64Array(k), m2: new Float64Array(k), t: 0, totalReward: 0 }
}

function recordPull(s: BanditState, arm: number, reward: number): BanditState {
  const counts = s.counts.slice()
  const means = s.means.slice()
  const m2 = s.m2.slice()
  const n = (counts[arm] ?? 0) + 1
  const old = means[arm] ?? 0
  const mean = old + (reward - old) / n
  counts[arm] = n
  means[arm] = mean
  m2[arm] = (m2[arm] ?? 0) + (reward - old) * (reward - mean)
  return { counts, means, m2, t: s.t + 1, totalReward: s.totalReward + reward }
}

const BANDIT_METRICS = {
  meanReward: { description: 'average reward per pull so far', direction: 'higher' },
  topArmShare: { description: 'share of pulls on the most-pulled arm' },
} as const

function banditStats(s: BanditState): Record<string, number> {
  return { meanReward: s.t === 0 ? 0 : s.totalReward / s.t, topArmShare: s.t === 0 ? 0 : maxOf(s.counts) / s.t }
}

interface BanditSpec<G extends BanditState, O> {
  readonly name: string
  readonly config: Json
  readonly metrics?: Agent<G, O, number>['metrics']
  init(base: BanditState): G
  greedy(state: G, observation: O): number
  /** Fold a pull into the agent-specific part of the state (the shared counts are already updated). */
  update?(state: G, arm: number, reward: number, observation: O, key: Key): G
  stats?(state: G): Readonly<Record<string, number>>
}

/** What a bandit agent is apart from how it chooses and what it reports. */
function banditBase<G extends BanditState, O>(
  k: number,
  spec: BanditSpec<G, O>,
): Omit<Agent<G, O, number>, 'act' | 'recording'> {
  return {
    name: spec.name,
    config: spec.config,
    metrics: { ...BANDIT_METRICS, ...(spec.metrics ?? {}) },
    init: () => spec.init(emptyBandit(k)),
    greedy: (s, o) => spec.greedy(s, o),
    learn: (s, t, key) => {
      const next = { ...s, ...recordPull(s, t.action, t.reward) }
      return spec.update === undefined ? next : spec.update(next, t.action, t.reward, t.observation, key)
    },
    stats: (s) => ({ ...banditStats(s), ...(spec.stats === undefined ? {} : spec.stats(s)) }),
  }
}

/** What a learning step of a context-free bandit agent can report. */
export interface BanditLearnChannels {
  readonly 'learn/counts': TensorSteps<'int32'>
  readonly 'learn/means': TensorSteps<'float64'>
}

const banditLearnChannels: ChannelTable<BanditLearnChannels> = {
  'learn/counts': stepChannels.int32('the pulls of each arm so far', 'arms'),
  'learn/means': stepChannels.float64('the sample mean reward of each arm', 'arms'),
}

const banditReport = (s: BanditState): LearnReport<BanditLearnChannels> => ({
  'learn/counts': () => cast(fromVector(s.counts), 'int32') as Tensor<'int32'>,
  'learn/means': () => fromVector(s.means),
})

/** What lies behind a pull of {@link ucb1} and {@link klUcb}. */
export interface Ucb1ActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/bounds': TensorSteps<'float64'>
}

const ucb1ActChannels: ChannelTable<Ucb1ActChannels> = {
  'act/values': stepChannels.float64('the sample mean reward of each arm', 'arms'),
  'act/bounds': stepChannels.float64(
    'the upper confidence bound of each arm (infinite for an arm never pulled)',
    'arms',
  ),
}

const valuesDecl = stepChannels.float64('the value of each arm that the choice is made from', 'arms')
const probabilitiesDecl = stepChannels.float64('the probability of choosing each arm', 'arms')

const entropy = (p: ArrayLike<number>): number => {
  let h = 0
  for (let i = 0; i < p.length; i++) {
    const x = p[i] ?? 0
    if (x > 0) h -= x * Math.log(x)
  }
  return h
}

// ------------------------------------------------------------------------------------------------- epsilon-greedy

/** Options of {@link epsilonGreedyBandit}. */
export interface EpsilonGreedyBanditOptions {
  /** Exploration rate: a constant (default 0.1) or a schedule over pulls. */
  readonly epsilon?: Rate
  /** A constant step size for the estimates (tracks drifting arms); default sample averages. */
  readonly alpha?: number
  /** Initial estimates (default 0; optimistic values drive early exploration). */
  readonly initialValue?: number
}

/** The state of {@link epsilonGreedyBandit}: the shared statistics and the action-value estimates. */
export interface EpsilonGreedyBanditState extends BanditState {
  readonly estimates: Float64Array
}

/** What a learning step of {@link epsilonGreedyBandit} can report. */
export interface EpsilonGreedyBanditLearnChannels extends BanditLearnChannels {
  readonly 'learn/estimates': TensorSteps<'float64'>
}

/** What lies behind a pull of {@link epsilonGreedyBandit}. */
export interface EpsilonGreedyBanditActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/probabilities': TensorSteps<'float64'>
  readonly 'act/explored': CountSteps
}

const epsilonLearnChannels: ChannelTable<EpsilonGreedyBanditLearnChannels> = {
  ...banditLearnChannels,
  'learn/estimates': stepChannels.float64('the estimate of the value of each arm', 'arms'),
}

const epsilonActChannels: ChannelTable<EpsilonGreedyBanditActChannels> = {
  'act/values': valuesDecl,
  'act/probabilities': probabilitiesDecl,
  'act/explored': stepChannels.integer('1 for a uniformly random arm, 0 for the greedy one'),
}

/**
 * The epsilon-greedy bandit agent of Sutton and Barto (chapter 2): estimates by sample averages (section 2.4) or a
 * constant step size for non-stationary arms (section 2.5), optimistic initial values (section 2.6), and the greedy
 * arm with probability `1 - epsilon` (ties broken at random), a uniformly random arm otherwise. Behind each pull it can
 * report its estimates, the probability of each arm and whether it explored.
 *
 * @param env - The bandit (its arms).
 * @param options - Exploration rate or schedule, step size and initial values.
 * @returns The agent.
 * @concept bandits
 * @index agent Epsilon-greedy bandit agent.
 * @example
 * ```ts
 * import { epsilonGreedyBandit } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = epsilonGreedyBandit(bernoulliBandit.create(), { alpha: 0.5, initialValue: 2 })
 * const t = { observation: 0, action: 1, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).estimates[1] // => 1.5
 * ```
 */
export function epsilonGreedyBandit(
  env: BanditSpaces,
  options: EpsilonGreedyBanditOptions = {},
): ObservableAgent<
  EpsilonGreedyBanditState,
  unknown,
  number,
  EpsilonGreedyBanditLearnChannels,
  EpsilonGreedyBanditActChannels
> {
  checkOptions('epsilonGreedyBandit', options, { epsilon: 'any', alpha: 'number', initialValue: 'number' })
  const k = arms(env, 'epsilonGreedyBandit')
  const epsilon = options.epsilon ?? 0.1
  const init = options.initialValue ?? 0
  const base = banditBase<EpsilonGreedyBanditState, unknown>(k, {
    name: 'epsilonGreedyBandit',
    config: {
      arms: k,
      epsilon: typeof epsilon === 'number' ? epsilon : 'schedule',
      alpha: options.alpha ?? 'sample-average',
      initialValue: init,
    },
    metrics: { epsilon: { description: 'exploration rate' } },
    init: (b) => ({ ...b, estimates: new Float64Array(k).fill(init) }),
    greedy: (s) => argmaxOf(s.estimates),
    update: (s, arm, reward) => {
      const estimates = s.estimates.slice()
      const step = options.alpha ?? 1 / (s.counts[arm] ?? 1)
      estimates[arm] = (estimates[arm] ?? 0) + step * (reward - (estimates[arm] ?? 0))
      return { ...s, estimates }
    },
    stats: (s) => ({ epsilon: rateAt(epsilon, s.t) }),
  })
  return observableAgent<
    EpsilonGreedyBanditState,
    unknown,
    number,
    EpsilonGreedyBanditLearnChannels,
    EpsilonGreedyBanditActChannels
  >({
    ...base,
    channels: { learn: epsilonLearnChannels, act: epsilonActChannels },
    decide: (s, _observation, key, step) => {
      const explored = step('explored', () => unit(foldIn(key, 0)) < rateAt(epsilon, s.t))
      return {
        action: step('action', () =>
          explored() ? randomIndex(foldIn(key, 1), k) : argmaxRandom(s.estimates, 0, k, foldIn(key, 2)),
        ),
        channels: {
          'act/values': step('act/values', () => fromVector(s.estimates)),
          'act/probabilities': step('act/probabilities', () =>
            fromVector(epsilonGreedyProbabilities(s.estimates, rateAt(epsilon, s.t), { ties: 'random' })),
          ),
          'act/explored': step('act/explored', () => Number(explored())),
        },
      }
    },
    report: (s) => ({ ...banditReport(s), 'learn/estimates': () => fromVector(s.estimates) }),
  })
}

// ---------------------------------------------------------------------------------------------------- UCB family

/** Options of {@link ucb1}. */
export interface Ucb1Options {
  /** The exploration constant `c` of `mean + sqrt(c log t / n)` (default 2, Auer et al.'s UCB1). */
  readonly c?: number
}

/**
 * UCB1 (Auer, Cesa-Bianchi and Fischer 2002): pull every arm once, then the arm with the largest upper confidence
 * bound `mean + sqrt(c log t / n)` (`ucb1Index` of `lib/rl`; the first such arm on ties). Its regret grows
 * logarithmically. Behind each pull it can report the sample means and the bounds it compared.
 *
 * @param env - The bandit.
 * @param options - The exploration constant.
 * @returns The agent.
 * @concept upper-confidence-bounds
 * @index agent UCB1 bandit agent; Thompson and EXP3 beside it.
 * @example
 * ```ts
 * import { ucb1 } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = ucb1(bernoulliBandit.create())
 * agent.act(agent.init(key(0)), 0, key(1)) // => 0
 * const asked = agent.withObservables({ act: { 'act/bounds': true } }).query(agent.init(key(0)), 0, key(1))
 * asked.observed['act/bounds'].data[0] // => Infinity
 * ```
 */
export function ucb1(
  env: BanditSpaces,
  options: Ucb1Options = {},
): ObservableAgent<BanditState, unknown, number, BanditLearnChannels, Ucb1ActChannels> {
  checkOptions('ucb1', options, { c: 'number' })
  const k = arms(env, 'ucb1')
  const c = options.c ?? 2
  const indices = (s: BanditState): number[] =>
    Array.from({ length: k }, (_, a) => ucb1Index(s.means[a] ?? 0, s.counts[a] ?? 0, s.t, c))
  const base = banditBase<BanditState, unknown>(k, {
    name: 'ucb1',
    config: { arms: k, c },
    init: (b) => b,
    greedy: (s) => argmaxOf(s.means),
  })
  return upperBoundAgent(base, indices)
}

/** An agent that pulls the arm of the largest upper bound, and reports the means and bounds it compared. */
function upperBoundAgent(
  base: Omit<Agent<BanditState, unknown, number>, 'act' | 'recording'>,
  indices: (s: BanditState) => number[],
): ObservableAgent<BanditState, unknown, number, BanditLearnChannels, Ucb1ActChannels> {
  return observableAgent<BanditState, unknown, number, BanditLearnChannels, Ucb1ActChannels>({
    ...base,
    channels: { learn: banditLearnChannels, act: ucb1ActChannels },
    decide: (s, _observation, _key, step) => {
      const bounds = step('bounds', () => indices(s))
      return {
        action: step('action', () => argmaxOf(bounds())),
        channels: {
          'act/values': step('act/values', () => fromVector(s.means)),
          'act/bounds': step('act/bounds', () => fromVector(bounds())),
        },
      }
    },
    report: banditReport,
  })
}

/** Options of {@link klUcb}. */
export interface KlUcbOptions {
  /** The reward family whose KL divergence defines the index (default Bernoulli). */
  readonly family?: BanditFamily
  /** The `c` of the `log t + c log log t` exploration budget (default 0). */
  readonly c?: number
  /** The reward variance, for the Gaussian family (default 1). */
  readonly variance?: number
}

/**
 * KL-UCB (Garivier and Cappe 2011): the arm whose index, the largest mean `q` with `n KL(mean, q) <= log t +
 * c log log t` for the chosen family (`klUcbIndex` of `lib/rl`), is highest. For Bernoulli arms it is asymptotically
 * optimal (it meets the Lai-Robbins bound) and beats UCB1.
 *
 * @param env - The bandit.
 * @param options - The family, `c` and the Gaussian variance.
 * @returns The agent.
 * @concept upper-confidence-bounds
 * @index agent KL-UCB bandit.
 * @example
 * ```ts
 * import { klUcb } from 'omai-engine/agents'
 * import { gaussianBandit } from 'omai-engine/environments'
 * klUcb(gaussianBandit.create(), { family: 'gaussian' }).name // => 'klUcb'
 * ```
 */
export function klUcb(
  env: BanditSpaces,
  options: KlUcbOptions = {},
): ObservableAgent<BanditState, unknown, number, BanditLearnChannels, Ucb1ActChannels> {
  checkOptions('klUcb', options, {
    family: ['gaussian', 'bernoulli', 'poisson', 'exponential'],
    c: 'number',
    variance: 'number',
  })
  const k = arms(env, 'klUcb')
  const family = options.family ?? 'bernoulli'
  const opts = { family, c: options.c ?? 0, variance: options.variance ?? 1 }
  const base = banditBase<BanditState, unknown>(k, {
    name: 'klUcb',
    config: { arms: k, ...opts },
    init: (b) => b,
    greedy: (s) => argmaxOf(s.means),
  })
  return upperBoundAgent(base, (s) =>
    Array.from({ length: k }, (_, a) => klUcbIndex(s.means[a] ?? 0, s.counts[a] ?? 0, s.t, opts)),
  )
}

// ---------------------------------------------------------------------------------------------- Thompson sampling

/** A reward in [0, 1] as a success or a failure: itself when 0 or 1, else drawn with that probability. */
function bernoulliTrial(reward: number, key: Key): boolean {
  const r = Math.min(Math.max(reward, 0), 1)
  return r === 0 || r === 1 ? r === 1 : unit(key) < r
}

/** Options of {@link thompsonBernoulli}. */
export interface ThompsonBernoulliOptions {
  /** The Beta prior `[a, b]` of every arm (default `[1, 1]`, uniform). */
  readonly prior?: readonly [number, number]
}

/** The state of {@link thompsonBernoulli}: the shared statistics and each arm's Beta posterior. */
export interface ThompsonBernoulliState extends BanditState {
  readonly alpha: Float64Array
  readonly beta: Float64Array
}

/** What a learning step of {@link thompsonBernoulli} can report: the Beta posterior of each arm beside the statistics. */
export interface ThompsonBernoulliLearnChannels extends BanditLearnChannels {
  readonly 'learn/alpha': TensorSteps<'float64'>
  readonly 'learn/beta': TensorSteps<'float64'>
}

/** What lies behind a pull of {@link thompsonBernoulli}. */
export interface ThompsonBernoulliActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/samples': TensorSteps<'float64'>
}

const thompsonBernoulliLearnChannels: ChannelTable<ThompsonBernoulliLearnChannels> = {
  ...banditLearnChannels,
  'learn/alpha': stepChannels.float64('the first parameter of the Beta posterior of each arm', 'arms'),
  'learn/beta': stepChannels.float64('the second parameter of the Beta posterior of each arm', 'arms'),
}

const thompsonBernoulliActChannels: ChannelTable<ThompsonBernoulliActChannels> = {
  'act/values': valuesDecl,
  'act/samples': stepChannels.float64('the success probability sampled for each arm', 'arms'),
}

/** A pull of a Bernoulli arm added to its Beta posterior; a reward in (0, 1) becomes a trial of that probability. */
function betaUpdate(
  s: ThompsonBernoulliState,
  arm: number,
  reward: number,
  _observation: unknown,
  key: Key,
): ThompsonBernoulliState {
  const alpha = s.alpha.slice()
  const beta = s.beta.slice()
  if (bernoulliTrial(reward, key)) alpha[arm] = (alpha[arm] ?? 0) + 1
  else beta[arm] = (beta[arm] ?? 0) + 1
  return { ...s, alpha, beta }
}

/**
 * Thompson sampling for Bernoulli arms (Thompson 1933; Agrawal and Goyal 2012): each arm has a Beta posterior over its
 * success probability; each pull draws one sample per arm (as a ratio of gamma variates) and pulls the largest.
 * Rewards in [0, 1] that are not 0 or 1 are first turned into Bernoulli trials with that success probability (the
 * key of `learn` draws them), Agrawal and Goyal's reduction.
 *
 * @param env - The bandit.
 * @param options - The Beta prior.
 * @returns The agent.
 * @concept thompson-sampling
 * @index agent Thompson sampling for Bernoulli arms.
 * @example
 * ```ts
 * import { thompsonBernoulli } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = thompsonBernoulli(bernoulliBandit.create())
 * const t = { observation: 0, action: 2, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * Array.from(agent.learn(agent.init(key(0)), t, key(1)).alpha) // => [1, 1, 2, 1, 1]
 * ```
 */
export function thompsonBernoulli(
  env: BanditSpaces,
  options: ThompsonBernoulliOptions = {},
): ObservableAgent<
  ThompsonBernoulliState,
  unknown,
  number,
  ThompsonBernoulliLearnChannels,
  ThompsonBernoulliActChannels
> {
  checkOptions('thompsonBernoulli', options, { prior: 'any' })
  const k = arms(env, 'thompsonBernoulli')
  const [a0, b0] = options.prior ?? [1, 1]
  const base = banditBase<ThompsonBernoulliState, unknown>(k, {
    name: 'thompsonBernoulli',
    config: { arms: k, prior: [a0, b0] },
    init: (b) => ({ ...b, alpha: new Float64Array(k).fill(a0), beta: new Float64Array(k).fill(b0) }),
    greedy: (s) =>
      argmaxOf(Array.from({ length: k }, (_, a) => (s.alpha[a] ?? 0) / ((s.alpha[a] ?? 0) + (s.beta[a] ?? 0)))),
    update: betaUpdate,
  })
  return observableAgent<
    ThompsonBernoulliState,
    unknown,
    number,
    ThompsonBernoulliLearnChannels,
    ThompsonBernoulliActChannels
  >({
    ...base,
    channels: { learn: thompsonBernoulliLearnChannels, act: thompsonBernoulliActChannels },
    decide: (s, _observation, key, step) => {
      const samples = step('samples', () => {
        const g = gammaVariates(key, [...s.alpha, ...s.beta])
        return Array.from({ length: k }, (_, a) => (g[a] ?? 0) / ((g[a] ?? 0) + (g[k + a] ?? 0)))
      })
      return {
        action: step('action', () => argmaxOf(samples())),
        channels: {
          'act/values': step('act/values', () => {
            const alpha = fromVector(s.alpha)
            return div(alpha, add(alpha, fromVector(s.beta))) as Tensor<'float64'>
          }),
          'act/samples': step('act/samples', () => fromVector(samples())),
        },
      }
    },
    report: (s) => ({
      ...banditReport(s),
      'learn/alpha': () => fromVector(s.alpha),
      'learn/beta': () => fromVector(s.beta),
    }),
  })
}

/** Options of {@link gittinsBernoulli}. */
export interface GittinsBernoulliOptions {
  /** The discount per pull the indices are computed for, in [0, 1) (default 0.95). */
  readonly discount?: number
  /** The Beta prior `[alpha, beta]` of every arm (default `[1, 1]`). */
  readonly prior?: readonly [number, number]
}

/** What lies behind a pull of {@link gittinsBernoulli}. */
export interface GittinsActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/indices': TensorSteps<'float64'>
}

const gittinsActChannels: ChannelTable<GittinsActChannels> = {
  'act/values': valuesDecl,
  'act/indices': stepChannels.float64('the Gittins index of each arm', 'arms'),
}

/**
 * The Gittins index policy for Bernoulli arms (Gittins 1979): each arm has a Beta posterior and an index, the sure
 * reward per pull that would be as good as keeping the option to play it; the arm of the largest index is pulled. It is
 * optimal for the discounted bandit. It does not explore for ever: with a discount below one it can settle on an arm
 * that is not the best.
 *
 * @param env - The bandit.
 * @param options - The discount the indices are for and the Beta prior.
 * @returns The agent; rewards in (0, 1) are turned into Bernoulli trials as in Thompson sampling.
 * @concept multi-armed-bandits
 * @index agent Gittins index policy for Bernoulli arms.
 * @example
 * ```ts
 * import { gittinsBernoulli } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = gittinsBernoulli(bernoulliBandit.create())
 * agent.act(agent.init(key(0)), 0, key(1)) // => 0
 * ```
 */
export function gittinsBernoulli(
  env: BanditSpaces,
  options: GittinsBernoulliOptions = {},
): ObservableAgent<ThompsonBernoulliState, unknown, number, ThompsonBernoulliLearnChannels, GittinsActChannels> {
  checkOptions('gittinsBernoulli', options, { discount: 'number', prior: 'any' })
  const k = arms(env, 'gittinsBernoulli')
  const [a0, b0] = options.prior ?? [1, 1]
  const discount = options.discount ?? 0.95
  // An arm's index depends on its posterior alone, so it is computed once for each posterior met.
  const known = new Map<string, number>()
  const indices = (s: ThompsonBernoulliState): number[] => {
    const names = Array.from({ length: k }, (_, a) => `${s.alpha[a]},${s.beta[a]}`)
    const missing = names.map((name, a) => (known.has(name) ? -1 : a)).filter((a) => a >= 0)
    if (missing.length > 0) {
      const found = toFlat(
        gittinsIndices(
          fromVector(missing.map((a) => s.alpha[a] ?? a0)),
          fromVector(missing.map((a) => s.beta[a] ?? b0)),
          // Enough to rank arms by; gittinsIndex's own defaults give the index to more digits.
          // The horizon is capped as gittinsIndex caps its own (2000 pulls), so a discount near one stays affordable.
          {
            discount,
            tol: 1e-4,
            horizon: discount === 0 ? 1 : Math.min(2000, Math.ceil(Math.log(1e-3) / Math.log(discount))),
          },
        ),
      ) as number[]
      for (const [i, a] of missing.entries()) known.set(names[a] as string, found[i] ?? 0)
    }
    return names.map((name) => known.get(name) as number)
  }
  const base = banditBase<ThompsonBernoulliState, unknown>(k, {
    name: 'gittinsBernoulli',
    config: { arms: k, prior: [a0, b0], discount },
    init: (b) => ({ ...b, alpha: new Float64Array(k).fill(a0), beta: new Float64Array(k).fill(b0) }),
    greedy: (s) =>
      argmaxOf(Array.from({ length: k }, (_, a) => (s.alpha[a] ?? 0) / ((s.alpha[a] ?? 0) + (s.beta[a] ?? 0)))),
    update: betaUpdate,
  })
  return observableAgent<ThompsonBernoulliState, unknown, number, ThompsonBernoulliLearnChannels, GittinsActChannels>({
    ...base,
    channels: { learn: thompsonBernoulliLearnChannels, act: gittinsActChannels },
    decide: (s, _observation, _key, step) => {
      const found = step('indices', () => indices(s))
      return {
        action: step('action', () => argmaxOf(found())),
        channels: {
          'act/values': step('act/values', () => {
            const alpha = fromVector(s.alpha)
            return div(alpha, add(alpha, fromVector(s.beta))) as Tensor<'float64'>
          }),
          'act/indices': step('act/indices', () => fromVector(found())),
        },
      }
    },
    report: (s) => ({
      ...banditReport(s),
      'learn/alpha': () => fromVector(s.alpha),
      'learn/beta': () => fromVector(s.beta),
    }),
  })
}

/** Options of {@link thompsonGaussian}. */
export interface ThompsonGaussianOptions {
  /** The known reward variance; when omitted the variance is unknown and estimated (a normal-gamma posterior). */
  readonly variance?: number
  /** Prior mean of every arm (default 0). */
  readonly priorMean?: number
  /** Prior variance of the means when the reward variance is known (default 1). */
  readonly priorVariance?: number
  /** Normal-gamma prior pseudo-count of the mean (default 1). */
  readonly kappa0?: number
  /** Normal-gamma prior shape (default 1). */
  readonly alpha0?: number
  /** Normal-gamma prior rate (default 1). */
  readonly beta0?: number
}

/** A Gaussian arm posterior: `N(mean, 1 / precision)` (known variance), or normal-gamma `(mean, kappa, shape, rate)`. */
export interface GaussianPosterior {
  readonly mean: number[]
  /** Precision of the mean (known variance), or the normal-gamma `kappa`. */
  readonly precision: number[]
  readonly shape?: number[]
  readonly rate?: number[]
}

/**
 * The posterior of every arm of a Gaussian Thompson-sampling state: conjugate normal updates with a known variance,
 * or the normal-gamma posterior over the mean and precision when the variance is estimated.
 *
 * @param state - The agent state (any bandit state: counts, means and spreads).
 * @param options - The options the agent was built with.
 * @returns Posterior parameters per arm.
 * @concept thompson-sampling
 * @example
 * ```ts
 * import { gaussianPosterior, thompsonGaussian } from 'omai-engine/agents'
 * import { gaussianBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = thompsonGaussian(gaussianBandit.create({ means: [0, 1] }), { variance: 1 })
 * const t = { observation: 0, action: 1, reward: 2, nextObservation: 0, terminated: false, truncated: false }
 * gaussianPosterior(agent.learn(agent.init(key(0)), t, key(1)), { variance: 1 }) // => { mean: [0, 1], precision: [1, 2] }
 * ```
 */
export function gaussianPosterior(state: BanditState, options: ThompsonGaussianOptions = {}): GaussianPosterior {
  const k = state.counts.length
  const mu0 = options.priorMean ?? 0
  const n = Array.from(state.counts)
  const xbar = Array.from(state.means)
  if (options.variance !== undefined) {
    const tau0 = 1 / (options.priorVariance ?? 1)
    const tau = 1 / options.variance
    const precision = n.map((ni) => tau0 + ni * tau)
    const mean = precision.map((p, a) => (tau0 * mu0 + tau * (n[a] ?? 0) * (xbar[a] ?? 0)) / p)
    return { mean, precision }
  }
  const kappa0 = options.kappa0 ?? 1
  const alpha0 = options.alpha0 ?? 1
  const beta0 = options.beta0 ?? 1
  const kappa = n.map((ni) => kappa0 + ni)
  const mean = kappa.map((kp, a) => (kappa0 * mu0 + (n[a] ?? 0) * (xbar[a] ?? 0)) / kp)
  const shape = n.map((ni) => alpha0 + ni / 2)
  const rate = Array.from({ length: k }, (_, a) => {
    const ni = n[a] ?? 0
    const d = (xbar[a] ?? 0) - mu0
    return beta0 + (state.m2[a] ?? 0) / 2 + (kappa0 * ni * d * d) / (2 * (kappa[a] ?? 1))
  })
  return { mean, precision: kappa, shape, rate }
}

/** What a learning step of {@link thompsonGaussian} can report: the posterior of each arm beside the statistics. */
export interface ThompsonGaussianLearnChannels extends BanditLearnChannels {
  readonly 'learn/posterior-means': TensorSteps<'float64'>
  readonly 'learn/posterior-precisions': TensorSteps<'float64'>
  readonly 'learn/posterior-shapes': TensorSteps<'float64'>
  readonly 'learn/posterior-rates': TensorSteps<'float64'>
}

/** What lies behind a pull of {@link thompsonGaussian}. */
export interface ThompsonGaussianActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/samples': TensorSteps<'float64'>
  readonly 'act/precisions': TensorSteps<'float64'>
}

const thompsonGaussianLearnChannels: ChannelTable<ThompsonGaussianLearnChannels> = {
  ...banditLearnChannels,
  'learn/posterior-means': stepChannels.float64('the posterior mean of the reward of each arm', 'arms'),
  'learn/posterior-precisions': stepChannels.float64(
    'the precision of the mean of each arm, or the normal-gamma kappa when the variance is estimated',
    'arms',
  ),
  'learn/posterior-shapes': stepChannels.float64(
    'the normal-gamma shape of each arm (empty when the reward variance is known)',
    'arms',
  ),
  'learn/posterior-rates': stepChannels.float64(
    'the normal-gamma rate of each arm (empty when the reward variance is known)',
    'arms',
  ),
}

const thompsonGaussianActChannels: ChannelTable<ThompsonGaussianActChannels> = {
  'act/values': valuesDecl,
  'act/samples': stepChannels.float64('the mean sampled for each arm', 'arms'),
  'act/precisions': stepChannels.float64(
    'the reward precision sampled for each arm (empty when the reward variance is known)',
    'arms',
  ),
}

/**
 * Thompson sampling for Gaussian arms: with a known reward variance each arm's mean has a normal posterior; with the
 * variance unknown (the default) a normal-gamma posterior, sampled as a precision `tau ~ Gamma(shape, rate)` and then
 * a mean `N(mean, 1 / (kappa tau))`. Each pull samples every arm's mean and pulls the largest.
 *
 * @param env - The bandit.
 * @param options - The known variance or the normal-gamma prior.
 * @returns The agent.
 * @concept thompson-sampling
 * @index agent Thompson sampling for Gaussian arms.
 * @example
 * ```ts
 * import { thompsonGaussian } from 'omai-engine/agents'
 * import { gaussianBandit } from 'omai-engine/environments'
 * thompsonGaussian(gaussianBandit.create(), { variance: 1 }).name // => 'thompsonGaussian'
 * ```
 */
export function thompsonGaussian(
  env: BanditSpaces,
  options: ThompsonGaussianOptions = {},
): ObservableAgent<BanditState, unknown, number, ThompsonGaussianLearnChannels, ThompsonGaussianActChannels> {
  checkOptions('thompsonGaussian', options, {
    variance: 'number',
    priorMean: 'number',
    priorVariance: 'number',
    kappa0: 'number',
    alpha0: 'number',
    beta0: 'number',
  })
  const k = arms(env, 'thompsonGaussian')
  const base = banditBase<BanditState, unknown>(k, {
    name: 'thompsonGaussian',
    config: {
      arms: k,
      variance: options.variance ?? 'estimated',
      priorMean: options.priorMean ?? 0,
      ...(options.variance === undefined
        ? { kappa0: options.kappa0 ?? 1, alpha0: options.alpha0 ?? 1, beta0: options.beta0 ?? 1 }
        : { priorVariance: options.priorVariance ?? 1 }),
    },
    init: (b) => b,
    greedy: (s) => argmaxOf(gaussianPosterior(s, options).mean),
  })
  return observableAgent<BanditState, unknown, number, ThompsonGaussianLearnChannels, ThompsonGaussianActChannels>({
    ...base,
    channels: { learn: thompsonGaussianLearnChannels, act: thompsonGaussianActChannels },
    decide: (s, _observation, key, step) => {
      const posterior = step('posterior', () => gaussianPosterior(s, options))
      const draws = step('draws', () => {
        const p = posterior()
        const z = normal(foldIn(key, 0), [k]).data
        if (p.shape === undefined || p.rate === undefined) {
          const samples = p.mean.map((m, a) => m + (z[a] ?? 0) / Math.sqrt(p.precision[a] ?? 1))
          return { samples, precisions: [] }
        }
        const g = gammaVariates(foldIn(key, 1), p.shape)
        const rate = p.rate
        const precisions = p.mean.map((_, a) => (g[a] ?? 1) / (rate[a] ?? 1))
        const samples = p.mean.map((m, a) => m + (z[a] ?? 0) / Math.sqrt((p.precision[a] ?? 1) * (precisions[a] ?? 1)))
        return { samples, precisions }
      })
      return {
        action: step('action', () => argmaxOf(draws().samples)),
        channels: {
          'act/values': step('act/values', () => fromVector(posterior().mean)),
          'act/samples': step('act/samples', () => fromVector(draws().samples)),
          'act/precisions': step('act/precisions', () => fromVector(draws().precisions)),
        },
      }
    },
    report: (s) => {
      let kept: GaussianPosterior | undefined
      const posterior = (): GaussianPosterior => {
        kept ??= gaussianPosterior(s, options)
        return kept
      }
      return {
        ...banditReport(s),
        'learn/posterior-means': () => fromVector(posterior().mean),
        'learn/posterior-precisions': () => fromVector(posterior().precision),
        'learn/posterior-shapes': () => fromVector(posterior().shape ?? []),
        'learn/posterior-rates': () => fromVector(posterior().rate ?? []),
      }
    },
  })
}

// --------------------------------------------------------------------------------------------------------- EXP3

/** Options of {@link exp3}. */
export interface Exp3Options {
  /** The exploration mixture `gamma` in (0, 1] (default 0.1). */
  readonly gamma?: number
  /** The range of the rewards, rescaled to [0, 1] (default `[0, 1]`). */
  readonly rewardRange?: readonly [number, number]
}

/** The state of {@link exp3}: the shared statistics, log-weights and the current arm probabilities. */
export interface Exp3State extends BanditState {
  readonly logWeights: Float64Array
  readonly probabilities: Float64Array
}

/** What a learning step of {@link exp3} can report. */
export interface Exp3LearnChannels extends BanditLearnChannels {
  readonly 'learn/log-weights': TensorSteps<'float64'>
  readonly 'learn/probabilities': TensorSteps<'float64'>
  readonly 'learn/estimate': RealSteps
}

/** What lies behind a pull of {@link exp3}. */
export interface Exp3ActChannels {
  readonly 'act/probabilities': TensorSteps<'float64'>
}

const exp3LearnChannels: ChannelTable<Exp3LearnChannels> = {
  ...banditLearnChannels,
  'learn/log-weights': stepChannels.float64('the logarithm of the weight of each arm', 'arms'),
  'learn/probabilities': probabilitiesDecl,
  'learn/estimate': stepChannels.real('the importance-weighted reward of the arm pulled'),
}

const exp3ActChannels: ChannelTable<Exp3ActChannels> = { 'act/probabilities': probabilitiesDecl }

/**
 * EXP3 (Auer, Cesa-Bianchi, Freund and Schapire 2002), for adversarial rewards: arm probabilities
 * `p_i = (1 - gamma) w_i / sum w + gamma / K`; after pulling arm `a` with reward `x` in [0, 1] the importance-weighted
 * estimate `x / p_a` multiplies its weight by `exp(gamma x / (p_a K))`. Weights are kept as logarithms. Its weak
 * regret against the best fixed arm is `O(sqrt(T K log K))`.
 *
 * @param env - The bandit.
 * @param options - `gamma` and the reward range.
 * @returns The agent.
 * @concept adversarial-bandits
 * @index agent EXP3 adversarial bandit.
 * @example
 * ```ts
 * import { exp3 } from 'omai-engine/agents'
 * import { adversarialBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = exp3(adversarialBandit.create({ arms: 2 }), { gamma: 0.5 })
 * Array.from(agent.init(key(0)).probabilities) // => [0.5, 0.5]
 * ```
 */
export function exp3(
  env: BanditSpaces,
  options: Exp3Options = {},
): ObservableAgent<Exp3State, unknown, number, Exp3LearnChannels, Exp3ActChannels> {
  checkOptions('exp3', options, { gamma: 'number', rewardRange: 'any' })
  const k = arms(env, 'exp3')
  const gamma = options.gamma ?? 0.1
  if (!(gamma > 0 && gamma <= 1)) throw new OmaiError('value', 'exp3: gamma must be in (0, 1]')
  const [lo, hi] = options.rewardRange ?? [0, 1]
  const probabilitiesOf = (lw: Float64Array): Float64Array => {
    const m = maxOf(lw)
    let total = 0
    const w = Array.from(lw, (x) => Math.exp(x - m))
    for (const x of w) total += x
    return Float64Array.from(w, (x) => ((1 - gamma) * x) / total + gamma / k)
  }
  // The reward brought to [0, 1], as the estimate takes it.
  const scaled = (reward: number): number => Math.min(Math.max((reward - lo) / (hi - lo), 0), 1)
  const base = banditBase<Exp3State, unknown>(k, {
    name: 'exp3',
    config: { arms: k, gamma, rewardRange: [lo, hi] },
    metrics: { entropy: { description: 'entropy of the arm probabilities' } },
    init: (b) => {
      const logWeights = new Float64Array(k)
      return { ...b, logWeights, probabilities: probabilitiesOf(logWeights) }
    },
    greedy: (s) => argmaxOf(s.probabilities),
    update: (s, arm, reward) => {
      const x = scaled(reward)
      const logWeights = s.logWeights.slice()
      logWeights[arm] = (logWeights[arm] ?? 0) + (gamma * x) / ((s.probabilities[arm] ?? 1) * k)
      return { ...s, logWeights, probabilities: probabilitiesOf(logWeights) }
    },
    stats: (s) => ({ entropy: entropy(s.probabilities) }),
  })
  return observableAgent<Exp3State, unknown, number, Exp3LearnChannels, Exp3ActChannels>({
    ...base,
    channels: { learn: exp3LearnChannels, act: exp3ActChannels },
    decide: (s, _observation, key, step) => ({
      action: step('action', () => categorical(key, Array.from(s.probabilities), []).data[0] ?? 0),
      channels: { 'act/probabilities': step('act/probabilities', () => fromVector(s.probabilities)) },
    }),
    report: (s, t, previous) => ({
      ...banditReport(s),
      'learn/log-weights': () => fromVector(s.logWeights),
      'learn/probabilities': () => fromVector(s.probabilities),
      'learn/estimate': () => scaled(t.reward) / (previous.probabilities[t.action] ?? 1),
    }),
  })
}

// ---------------------------------------------------------------------------------------------- gradient bandits

/** Options of {@link gradientBandit}. */
export interface GradientBanditOptions {
  /** The step size of the preferences (default 0.1). */
  readonly alpha?: number
  /** Subtract the average reward as a baseline (default true). */
  readonly baseline?: boolean
  /** A constant step size for the baseline (default the sample average of all rewards). */
  readonly baselineAlpha?: number
}

/** The state of {@link gradientBandit}: the shared statistics, preferences, the baseline and the policy. */
export interface GradientBanditState extends BanditState {
  readonly preferences: Float64Array
  readonly baseline: number
  readonly probabilities: Float64Array
}

/** What a learning step of {@link gradientBandit} can report. */
export interface GradientBanditLearnChannels extends BanditLearnChannels {
  readonly 'learn/preferences': TensorSteps<'float64'>
  readonly 'learn/probabilities': TensorSteps<'float64'>
  readonly 'learn/baseline': RealSteps
  readonly 'learn/advantage': RealSteps
}

/** What lies behind a pull of {@link gradientBandit}. */
export interface GradientBanditActChannels {
  readonly 'act/preferences': TensorSteps<'float64'>
  readonly 'act/probabilities': TensorSteps<'float64'>
}

const preferencesDecl = stepChannels.float64('the preference for each arm', 'arms')

const gradientBanditLearnChannels: ChannelTable<GradientBanditLearnChannels> = {
  ...banditLearnChannels,
  'learn/preferences': preferencesDecl,
  'learn/probabilities': probabilitiesDecl,
  'learn/baseline': stepChannels.real('the average reward the next advantage is measured from'),
  'learn/advantage': stepChannels.real('the reward of the pull above the baseline'),
}

const gradientBanditActChannels: ChannelTable<GradientBanditActChannels> = {
  'act/preferences': preferencesDecl,
  'act/probabilities': probabilitiesDecl,
}

/**
 * The gradient bandit algorithm (Sutton and Barto, section 2.8): a softmax policy over preferences `H`, updated by
 * stochastic gradient ascent on the expected reward, `H_a += alpha (R - baseline) (1 - pi_a)` for the pulled arm and
 * `H_b -= alpha (R - baseline) pi_b` for the others, with the average reward as the baseline.
 *
 * @param env - The bandit.
 * @param options - Step size and baseline.
 * @returns The agent.
 * @concept policy-gradient
 * @index agent Gradient bandit.
 * @example
 * ```ts
 * import { gradientBandit } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = gradientBandit(bernoulliBandit.create({ probs: [0.5, 0.5] }), { alpha: 1, baseline: false })
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * Array.from(agent.learn(agent.init(key(0)), t, key(1)).preferences) // => [0.5, -0.5]
 * ```
 */
export function gradientBandit(
  env: BanditSpaces,
  options: GradientBanditOptions = {},
): ObservableAgent<GradientBanditState, unknown, number, GradientBanditLearnChannels, GradientBanditActChannels> {
  checkOptions('gradientBandit', options, { alpha: 'number', baseline: 'boolean', baselineAlpha: 'number' })
  const k = arms(env, 'gradientBandit')
  const alpha = options.alpha ?? 0.1
  const useBaseline = options.baseline ?? true
  const policy = (h: Float64Array): Float64Array => Float64Array.from(boltzmannProbabilities(h, 1))
  // The baseline is the average of the rewards before this one, and the first reward itself on the first pull (Sutton
  // and Barto, equation 2.12).
  const advantageOf = (pulls: number, average: number, reward: number): number =>
    useBaseline ? reward - (pulls === 1 ? reward : average) : reward
  const base = banditBase<GradientBanditState, unknown>(k, {
    name: 'gradientBandit',
    config: { arms: k, alpha, baseline: useBaseline, baselineAlpha: options.baselineAlpha ?? 'sample-average' },
    metrics: { entropy: { description: 'entropy of the softmax policy' } },
    init: (b) => {
      const preferences = new Float64Array(k)
      return { ...b, preferences, baseline: 0, probabilities: policy(preferences) }
    },
    greedy: (s) => argmaxOf(s.preferences),
    update: (s, arm, reward) => {
      const advantage = advantageOf(s.t, s.baseline, reward)
      const preferences = Float64Array.from(
        s.preferences,
        (h, b) => h + alpha * advantage * ((b === arm ? 1 : 0) - (s.probabilities[b] ?? 0)),
      )
      const step = options.baselineAlpha ?? 1 / s.t
      return {
        ...s,
        preferences,
        probabilities: policy(preferences),
        baseline: s.baseline + step * (reward - s.baseline),
      }
    },
    stats: (s) => ({ entropy: entropy(s.probabilities) }),
  })
  return observableAgent<GradientBanditState, unknown, number, GradientBanditLearnChannels, GradientBanditActChannels>({
    ...base,
    channels: { learn: gradientBanditLearnChannels, act: gradientBanditActChannels },
    decide: (s, _observation, key, step) => ({
      action: step('action', () => categorical(key, Array.from(s.probabilities), []).data[0] ?? 0),
      channels: {
        'act/preferences': step('act/preferences', () => fromVector(s.preferences)),
        'act/probabilities': step('act/probabilities', () => fromVector(s.probabilities)),
      },
    }),
    report: (s, t, previous) => ({
      ...banditReport(s),
      'learn/preferences': () => fromVector(s.preferences),
      'learn/probabilities': () => fromVector(s.probabilities),
      'learn/baseline': () => s.baseline,
      'learn/advantage': () => advantageOf(s.t, previous.baseline, t.reward),
    }),
  })
}

// ------------------------------------------------------------------------------------------------ linear bandits

/** Per-arm feature vectors, the observation of a contextual linear bandit. */
export type ArmFeatures = readonly (readonly number[])[]

/** Options shared by {@link linUcb} and {@link linearThompson}. */
export interface LinearBanditOptions {
  /** The ridge penalty `lambda` (the prior precision; default 1). */
  readonly lambda?: number
  /** One model shared by all arms (default, as in contextualLinearBandit) or a disjoint model per arm (Li et al.). */
  readonly model?: 'shared' | 'disjoint'
  /** The feature dimension (default from the observation space). */
  readonly dimension?: number
}

/** The state of a linear bandit agent: ridge statistics, estimates and Cholesky factors of each model. */
export interface LinearBanditState extends BanditState {
  readonly dimension: number
  /** `A = lambda I + sum x x^T` of each model (row-major `d * d`). */
  readonly A: readonly Float64Array[]
  /** `b = sum r x` of each model. */
  readonly b: readonly Float64Array[]
  /** The ridge estimate `theta = A^{-1} b` of each model. */
  readonly theta: readonly Float64Array[]
  /** The lower Cholesky factor of each `A`. */
  readonly L: readonly Float64Array[]
}

function dimensionOf(env: BanditSpaces, options: LinearBanditOptions, name: string): number {
  if (options.dimension !== undefined) return options.dimension
  const space = env.observationSpace
  if (space?.kind === 'tuple' && space.spaces[0] !== undefined) return flatDim(space.spaces[0])
  throw new OmaiError('value', `${name}: give the feature dimension`)
}

function linearInit(base: BanditState, models: number, d: number, lambda: number): LinearBanditState {
  const eye = new Float64Array(d * d)
  for (let i = 0; i < d; i++) eye[i * d + i] = lambda
  const root = new Float64Array(d * d)
  for (let i = 0; i < d; i++) root[i * d + i] = Math.sqrt(lambda)
  return {
    ...base,
    dimension: d,
    A: Array.from({ length: models }, () => eye.slice()),
    b: Array.from({ length: models }, () => new Float64Array(d)),
    theta: Array.from({ length: models }, () => new Float64Array(d)),
    L: Array.from({ length: models }, () => root.slice()),
  }
}

function linearUpdate(s: LinearBanditState, m: number, x: readonly number[], reward: number): LinearBanditState {
  const d = s.dimension
  const A = (s.A[m] as Float64Array).slice()
  const b = (s.b[m] as Float64Array).slice()
  for (let i = 0; i < d; i++) {
    b[i] = (b[i] ?? 0) + reward * (x[i] ?? 0)
    for (let j = 0; j < d; j++) A[i * d + j] = (A[i * d + j] ?? 0) + (x[i] ?? 0) * (x[j] ?? 0)
  }
  const L = cholesky(fromStorage(A, [d, d], 'float64'))
  const theta = Float64Array.from(toFlat(choSolve(L, fromStorage(b, [d], 'float64'))))
  const replace = <T>(xs: readonly T[], v: T): T[] => xs.map((old, i) => (i === m ? v : old))
  return {
    ...s,
    A: replace(s.A, A),
    b: replace(s.b, b),
    theta: replace(s.theta, theta),
    L: replace(s.L, Float64Array.from(toFlat(L))),
  }
}

/** `sqrt(x^T A^{-1} x) = |L^{-1} x|` for the Cholesky factor `L` of `A`. */
function confidenceWidth(L: Float64Array, x: readonly number[], d: number): number {
  return dnrm2(toFlat(solveTriangular(fromStorage(L, [d, d], 'float64'), [...x], { lower: true })))
}

/** What a learning step of {@link linUcb} and {@link linearThompson} can report. */
export interface LinearBanditLearnChannels extends BanditLearnChannels {
  readonly 'learn/theta': TensorSteps<'float64'>
}

const linearLearnChannels: ChannelTable<LinearBanditLearnChannels> = {
  ...banditLearnChannels,
  'learn/theta': stepChannels.float64('the ridge estimate of the coefficients of each model', 'models', 'dimension'),
}

const matrixOf = (rows: readonly Float64Array[]): Tensor<'float64'> =>
  stack(rows.map((row) => fromVector(row))) as Tensor<'float64'>

const linearReport = (s: LinearBanditState): LearnReport<LinearBanditLearnChannels> => ({
  ...banditReport(s),
  'learn/theta': () => matrixOf(s.theta),
})

/** A linear bandit apart from how it chooses, with which model each arm reads. */
function linearBase(
  env: BanditSpaces,
  options: LinearBanditOptions,
  name: string,
  extra: Readonly<Record<string, Json>>,
): {
  readonly base: Omit<Agent<LinearBanditState, ArmFeatures, number>, 'act' | 'recording'>
  readonly modelOf: (arm: number) => number
} {
  const k = arms(env, name)
  const d = dimensionOf(env, options, name)
  const shared = (options.model ?? 'shared') === 'shared'
  const lambda = options.lambda ?? 1
  const modelOf = (arm: number): number => (shared ? 0 : arm)
  const base = banditBase<LinearBanditState, ArmFeatures>(k, {
    name,
    config: { arms: k, dimension: d, lambda, model: shared ? 'shared' : 'disjoint', ...extra },
    init: (b) => linearInit(b, shared ? 1 : k, d, lambda),
    greedy: (s, features) => argmaxOf(features.map((x, a) => ddot(s.theta[modelOf(a)] as Float64Array, x))),
    update: (s, arm, reward, features) => linearUpdate(s, modelOf(arm), features[arm] ?? [], reward),
  })
  return { base, modelOf }
}

/** Options of {@link linUcb}. */
export interface LinUcbOptions extends LinearBanditOptions {
  /** The width multiplier `alpha` of the confidence bound (default 1). */
  readonly alpha?: number
}

/** What lies behind a pull of {@link linUcb}. */
export interface LinUcbActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/bounds': TensorSteps<'float64'>
}

const linUcbActChannels: ChannelTable<LinUcbActChannels> = {
  'act/values': valuesDecl,
  'act/bounds': stepChannels.float64('the upper confidence bound of each arm', 'arms'),
}

/**
 * LinUCB (Li, Chu, Langford and Schapire 2010) for arms described by feature vectors with linear expected rewards:
 * ridge regression `theta = A^{-1} b` with `A = lambda I + sum x x^T` (kept as a Cholesky factor, `lib/numerics/linalg`)
 * and the arm maximising `theta . x + alpha sqrt(x^T A^{-1} x)`. One model is shared by the arms (the setting of
 * contextualLinearBandit), or each arm has its own (Li et al.'s disjoint model).
 *
 * @param env - The contextual bandit (observations are one feature vector per arm).
 * @param options - `alpha`, the ridge penalty, shared or disjoint models and the dimension.
 * @returns The agent.
 * @concept contextual-bandits
 * @index agent LinUCB contextual bandit.
 * @example
 * ```ts
 * import { linUcb } from 'omai-engine/agents'
 * import { contextualLinearBandit } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = linUcb(contextualLinearBandit.create({ arms: 2, dimension: 2 }), { lambda: 3 })
 * const t = { observation: [[1, 0], [0, 1]], action: 0, reward: 2, nextObservation: [[1, 0], [0, 1]], terminated: false, truncated: false }
 * Array.from(agent.learn(agent.init(key(0)), t, key(1)).theta[0] ?? []) // => [0.5, 0]
 * ```
 */
export function linUcb(
  env: BanditSpaces,
  options: LinUcbOptions = {},
): ObservableAgent<LinearBanditState, ArmFeatures, number, LinearBanditLearnChannels, LinUcbActChannels> {
  checkOptions('linUcb', options, {
    alpha: 'number',
    lambda: 'number',
    model: ['shared', 'disjoint'],
    dimension: 'number',
  })
  const alpha = options.alpha ?? 1
  const { base, modelOf } = linearBase(env, options, 'linUcb', { alpha })
  return observableAgent<LinearBanditState, ArmFeatures, number, LinearBanditLearnChannels, LinUcbActChannels>({
    ...base,
    channels: { learn: linearLearnChannels, act: linUcbActChannels },
    decide: (s, features, _key, step) => {
      const values = step('values', () => features.map((x, a) => ddot(s.theta[modelOf(a)] as Float64Array, x)))
      const bounds = step('bounds', () =>
        features.map(
          (x, a) => (values()[a] ?? 0) + alpha * confidenceWidth(s.L[modelOf(a)] as Float64Array, x, s.dimension),
        ),
      )
      return {
        action: step('action', () => argmaxOf(bounds())),
        channels: {
          'act/values': step('act/values', () => fromVector(values())),
          'act/bounds': step('act/bounds', () => fromVector(bounds())),
        },
      }
    },
    report: linearReport,
  })
}

/** Options of {@link linearThompson}. */
export interface LinearThompsonOptions extends LinearBanditOptions {
  /** The scale `v` of the posterior `N(theta, v^2 A^{-1})` (default 1; the reward noise's standard deviation). */
  readonly v?: number
}

/** What lies behind a pull of {@link linearThompson}. */
export interface LinearThompsonActChannels {
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/theta': TensorSteps<'float64'>
  readonly 'act/samples': TensorSteps<'float64'>
}

const linearThompsonActChannels: ChannelTable<LinearThompsonActChannels> = {
  'act/values': valuesDecl,
  'act/theta': stepChannels.float64('the coefficients sampled for each model', 'models', 'dimension'),
  'act/samples': stepChannels.float64('the reward of each arm under the sampled coefficients', 'arms'),
}

/**
 * Linear Thompson sampling (Agrawal and Goyal 2013): sample `theta~ ~ N(theta, v^2 A^{-1})` from the ridge posterior
 * (`theta + v L^{-T} z` with the Cholesky factor `L` of `A`) and pull the arm maximising `theta~ . x`; one sample is
 * shared by all arms of a shared model.
 *
 * @param env - The contextual bandit.
 * @param options - The posterior scale `v`, the ridge penalty, shared or disjoint models and the dimension.
 * @returns The agent.
 * @concept thompson-sampling
 * @index agent Linear Thompson sampling.
 * @example
 * ```ts
 * import { linearThompson } from 'omai-engine/agents'
 * import { contextualLinearBandit } from 'omai-engine/environments'
 * linearThompson(contextualLinearBandit.create(), { v: 0.5 }).name // => 'linearThompson'
 * ```
 */
export function linearThompson(
  env: BanditSpaces,
  options: LinearThompsonOptions = {},
): ObservableAgent<LinearBanditState, ArmFeatures, number, LinearBanditLearnChannels, LinearThompsonActChannels> {
  checkOptions('linearThompson', options, {
    v: 'number',
    lambda: 'number',
    model: ['shared', 'disjoint'],
    dimension: 'number',
  })
  const v = options.v ?? 1
  const { base, modelOf } = linearBase(env, options, 'linearThompson', { v })
  return observableAgent<LinearBanditState, ArmFeatures, number, LinearBanditLearnChannels, LinearThompsonActChannels>({
    ...base,
    channels: { learn: linearLearnChannels, act: linearThompsonActChannels },
    decide: (s, features, key, step) => {
      const draws = step('draws', () => {
        const d = s.dimension
        return s.theta.map((theta, m) => {
          const z = normal(foldIn(key, m), [d])
          const L = fromStorage(s.L[m] as Float64Array, [d, d], 'float64')
          const noise = toFlat(solveTriangular(L, z, { lower: true, transpose: true }))
          return Float64Array.from(theta, (x, i) => x + v * (noise[i] ?? 0))
        })
      })
      const samples = step('samples', () => features.map((x, a) => ddot(draws()[modelOf(a)] as Float64Array, x)))
      return {
        action: step('action', () => argmaxOf(samples())),
        channels: {
          'act/values': step('act/values', () =>
            fromVector(features.map((x, a) => ddot(s.theta[modelOf(a)] as Float64Array, x))),
          ),
          'act/theta': step('act/theta', () => matrixOf(draws())),
          'act/samples': step('act/samples', () => fromVector(samples())),
        },
      }
    },
    report: linearReport,
  })
}

// ------------------------------------------------------------------------------------------------------ running

/** The paths the bandit run logs, as a type. */
export type BanditPath = 'bandit/arm' | 'bandit/reward' | 'bandit/regret' | 'bandit/estimate' | 'bandit/counts'

/**
 * What the bandit run logs, by path: the arm pulled, the reward it paid, the cumulative pseudo-regret after the pull
 * (from the environment's oracle), and, for agents that keep sample statistics, their estimate of each arm's mean and
 * the pulls of each arm.
 */
export const banditContract: Contract<unknown, BanditPath> = defineContract({
  'bandit/arm': scalar({ description: 'the arm pulled at this step' }),
  'bandit/reward': scalar({ description: 'the reward the pull paid' }),
  'bandit/regret': scalar({ description: 'the cumulative pseudo-regret after the pull' }),
  'bandit/estimate': tensor({
    role: 'state',
    shape: ['arms'],
    description: "the agent's estimated mean reward of each arm",
  }),
  'bandit/counts': tensor({ role: 'state', shape: ['arms'], description: 'the pulls of each arm so far' }),
})

/**
 * The state of {@link banditAlgorithm}: the agent, the environment and the pulls so far. The histories are journals
 * (`omai-engine/rl`'s `withHeads`): every state is immutable, and a state kept for later keeps the pulls it had.
 */
export interface BanditAlgorithmState<G, S, O> {
  /** The agent's state. */
  readonly agent: G
  /** The environment's state before the next pull. */
  readonly envState: S
  /** The observation before the next pull. */
  readonly observation: O
  /** Pulls made. */
  readonly t: number
  /** The arms pulled, in order. */
  readonly actions: readonly number[]
  /** The rewards received. */
  readonly rewards: readonly number[]
  /** The cumulative pseudo-regret after each pull. */
  readonly regret: readonly number[]
}

/** Options of {@link banditAlgorithm}. */
export interface BanditAlgorithmOptions {
  /** Stop after this many pulls (default: run until the step budget). */
  readonly pulls?: number
}

/** What {@link banditAlgorithm} writes. */
export interface BanditChannels {
  readonly 'bandit/arm': CountSteps
  readonly 'bandit/reward': RealSteps
  readonly 'bandit/regret': RealSteps
  readonly 'bandit/estimate': TensorSteps<'float64'>
  readonly 'bandit/counts': TensorSteps<'int32'>
}

/**
 * The channels of {@link banditAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { banditChannels } from 'omai-engine/agents'
 * Object.keys(banditChannels).length // => 5
 * ```
 */
export const banditChannels: ChannelTable<BanditChannels> = {
  'bandit/arm': stepChannels.integer(banditContract['bandit/arm'].description),
  'bandit/reward': stepChannels.real(banditContract['bandit/reward'].description),
  'bandit/regret': stepChannels.real(banditContract['bandit/regret'].description),
  'bandit/estimate': stepChannels.float64(banditContract['bandit/estimate'].description, 'arms'),
  'bandit/counts': stepChannels.int32(banditContract['bandit/counts'].description, 'arms'),
}

/**
 * A learning agent pulling a bandit's arms as an Algorithm: each step lets the agent choose an arm, pulls it, lets the
 * agent learn from the reward, and measures the pseudo-regret of the pull against the environment's oracle. The
 * state serialises, so a run can be resumed or sought; the paths of {@link banditContract} give the arm, reward and
 * regret of each pull and the agent's estimates.
 *
 * @param env - The bandit (with an oracle and discrete arms).
 * @param agent - The agent (see {@link banditStrategies} for a table of them).
 * @param options - The number of pulls; the run gives the keys (the agent and the reset draw from the init key, each
 *   pull from its step key).
 * @returns The algorithm.
 * @throws OmaiError with code `value` when the environment has no oracle.
 * @concept regret
 * @index algorithm A bandit agent pulling arms, one pull per step.
 * @example
 * ```ts
 * import { banditAlgorithm, ucb1 } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const env = bernoulliBandit.create({ probs: [0.25, 0.75] })
 * runAlgorithm(banditAlgorithm(env, ucb1(env)), { maxSteps: 2 }).state.regret // => [0.5, 0.5]
 * ```
 */
export function banditAlgorithm<G, S, O>(
  env: Env<S, O, number>,
  agent: Agent<G, O, number>,
  options: BanditAlgorithmOptions = {},
): Algorithm<BanditAlgorithmState<G, S, O>, BanditPath> {
  checkOptions('banditAlgorithm', options, { pulls: 'number' })
  if (!isBandit(env)) throw new OmaiError('value', `runBandit: ${env.spec.id} has no oracle or discrete arms`)
  const oracle = env.oracle
  const schema = withContract(channels({}), banditContract)
  return {
    name: `bandit:${agent.name}`,
    config: { env: env.spec.id, agent: agent.config, pulls: options.pulls ?? null } as Json,
    schema: agent.recording === undefined ? schema : withContract(schema, agent.recording.sources),
    init: (k) => {
      const r = env.reset(foldIn(k, 1))
      const fields = { agent: agent.init(foldIn(k, 0)), envState: r.state, observation: r.observation, t: 0 }
      return withHeads<BanditAlgorithmState<G, S, O>>(fields, {
        actions: emptyHead(),
        rewards: emptyHead(),
        regret: emptyHead(),
      })
    },
    step: (s, ctx) => {
      const k = ctx.key
      const action = actAndRecord(agent, s.agent, s.observation, foldIn(k, 0), ctx)
      const step = env.step(s.envState, action, foldIn(k, 1))
      const heads = {
        actions: headOf<number>(s, 'actions'),
        rewards: headOf<number>(s, 'rewards'),
        regret: headOf<number>(s, 'regret'),
      }
      const regret =
        (heads.regret.journal.last(heads.regret.count) ?? 0) +
        (oracle.optimalExpectedReward(s.envState) - oracle.expectedReward(s.envState, action))
      const g = learnAndRecord(
        agent,
        s.agent,
        {
          observation: s.observation,
          action,
          reward: step.reward,
          nextObservation: step.observation,
          terminated: step.terminated,
          truncated: step.truncated,
        },
        foldIn(k, 2),
        ctx,
      )
      let envState = step.state
      let observation = step.observation
      if (step.terminated || step.truncated) {
        const r = env.reset(foldIn(k, 3))
        envState = r.state
        observation = r.observation
      }
      if (ctx.wants('bandit/arm')) ctx.log('bandit/arm', action)
      if (ctx.wants('bandit/reward')) ctx.log('bandit/reward', step.reward)
      if (ctx.wants('bandit/regret')) ctx.log('bandit/regret', regret)
      const stats = (g ?? {}) as { readonly means?: Float64Array; readonly counts?: Float64Array }
      if (stats.means !== undefined && ctx.wants('bandit/estimate'))
        ctx.log('bandit/estimate', Float64Array.from(stats.means))
      if (stats.counts !== undefined && ctx.wants('bandit/counts'))
        ctx.log('bandit/counts', Float64Array.from(stats.counts))
      // The histories are journals: the newest state appends in place, and every older state keeps its own prefix.
      return withHeads<BanditAlgorithmState<G, S, O>>(
        { agent: g, envState, observation, t: s.t + 1 },
        {
          actions: pushHead(heads.actions, action),
          rewards: pushHead(heads.rewards, step.reward),
          regret: pushHead(heads.regret, regret),
        },
      )
    },
    done: (s) => {
      const rewards = headOf<number>(s, 'rewards')
      // A reward of -Infinity (a forbidden arm) is one the agent learns from, and the regret it costs is infinite.
      return (
        (Number.isNaN(rewards.journal.last(rewards.count) ?? 0) ? 'diverged' : undefined) ??
        (options.pulls !== undefined && s.t >= options.pulls ? 'completed' : undefined)
      )
    },
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'a reward is not a number'
      return status === 'completed' && options.pulls !== undefined ? `all ${options.pulls} pulls are made` : undefined
    },
  }
}

/**
 * What builds a bandit agent from the arms. Every strategy can report the pulls and means of the arms; the channels of
 * its own, and those behind a choice, are on the types of the agent's own factory.
 */
export type BanditStrategyBuilder = (
  env: BanditSpaces,
) => ObservableAgent<BanditState, unknown, number, BanditLearnChannels, Record<never, never>>

/** What a bandit strategy can do, for validity rules and selectors. */
export interface BanditStrategyProperties {
  /** How it balances exploring and exploiting. */
  readonly principle: 'random-exploration' | 'optimism' | 'posterior-sampling' | 'adversarial' | 'preference' | 'index'
  /** Whether its regret grows only logarithmically in the stochastic setting. */
  readonly logarithmicRegret: boolean
}

/**
 * The bandit strategies as one slot, each with its own knobs: `epsilon-greedy`, `ucb1` (optimism), `kl-ucb`,
 * `thompson-bernoulli` (posterior sampling), `gittins` (optimal for discounted rewards), `exp3` (adversarial) and the
 * `gradient` bandit.
 *
 * @concept multi-armed-bandits
 * @index table Bandit strategies as one slot.
 * @example
 * ```ts
 * import { banditStrategies } from 'omai-engine/agents'
 * banditStrategies.where((p) => p.logarithmicRegret) // => ['ucb1', 'kl-ucb', 'thompson-bernoulli']
 * ```
 */
export const banditStrategies: OptionTable<BanditStrategyBuilder, BanditStrategyProperties> = optionTable<
  BanditStrategyBuilder,
  BanditStrategyProperties
>(
  {
    'epsilon-greedy': {
      description: 'the best arm so far, a random one with probability epsilon',
      properties: { principle: 'random-exploration', logarithmicRegret: false },
      space: dict({ epsilon: real(0, 1, { default: 0.1, label: 'epsilon' }) }),
      make: (config) => (env) => epsilonGreedyBandit(env, { epsilon: Number(config['epsilon'] ?? 0.1) }),
    },
    ucb1: {
      description: 'the arm with the largest upper confidence bound',
      properties: { principle: 'optimism', logarithmicRegret: true },
      space: dict({ c: real(0.1, 10, { default: 2, label: 'exploration constant c' }) }),
      make: (config) => (env) => ucb1(env, { c: Number(config['c'] ?? 2) }),
    },
    'kl-ucb': {
      description: 'the arm with the largest KL upper confidence bound (Bernoulli)',
      properties: { principle: 'optimism', logarithmicRegret: true },
      space: dict({ c: real(0, 5, { default: 0, label: 'c of the exploration budget' }) }),
      make: (config) => (env) => klUcb(env, { c: Number(config['c'] ?? 0) }),
    },
    'thompson-bernoulli': {
      description: 'pull the arm whose sampled success probability is largest',
      properties: { principle: 'posterior-sampling', logarithmicRegret: true },
      space: dict({}),
      make: () => (env) => thompsonBernoulli(env),
    },
    gittins: {
      description: 'the arm with the largest Gittins index (Bernoulli, discounted)',
      properties: { principle: 'index', logarithmicRegret: false },
      // Up to 0.99: the indices cost the square of the horizon, which grows as 1 / (1 - discount).
      space: dict({ discount: real(0, 0.99, { default: 0.95, label: 'discount of the indices' }) }),
      make: (config) => (env) => gittinsBernoulli(env, { discount: Number(config['discount'] ?? 0.95) }),
    },
    exp3: {
      description: 'exponential weights with uniform exploration, for adversarial rewards',
      properties: { principle: 'adversarial', logarithmicRegret: false },
      space: dict({ gamma: real(0.01, 1, { default: 0.1, label: 'exploration mixture gamma' }) }),
      make: (config) => (env) => exp3(env, { gamma: Number(config['gamma'] ?? 0.1) }),
    },
    gradient: {
      description: 'gradient ascent on arm preferences with a softmax policy',
      properties: { principle: 'preference', logarithmicRegret: false },
      space: dict({ alpha: real(0.001, 1, { default: 0.1, label: 'step size alpha' }) }),
      make: (config) => (env) => gradientBandit(env, { alpha: Number(config['alpha'] ?? 0.1) }),
    },
  },
  {
    default: 'ucb1',
    label: 'bandit strategy',
    description: 'How an agent chooses which arm to pull.',
  },
)

/** Result of {@link runBandit}. */
export interface BanditRun<G> {
  readonly agent: G
  readonly actions: number[]
  readonly rewards: number[]
  /** Cumulative pseudo-regret after each pull (from the environment's oracle). */
  readonly regret: number[]
}

/**
 * Run a learning agent on a bandit for a number of pulls and measure its cumulative pseudo-regret with the
 * environment's oracle (`cumulativeRegret` of `lib/rl`), which `trainAgent` cannot see because it needs the
 * environment state before every pull. Keys derive from the run key and the pull number. This is
 * {@link banditAlgorithm} run to the end. For an {@link ObservableAgent} the result has `observed`: the channels
 * switched on, a series each.
 *
 * @param env - The bandit (with an oracle).
 * @param agent - The agent.
 * @param options - Pulls (default the horizon, else 1000) and the key or seed.
 * @returns The final agent state, the actions, rewards and cumulative regret.
 * @throws OmaiError with code `value` when the environment has no oracle.
 * @concept regret
 * @example
 * ```ts
 * import { runBandit, ucb1 } from 'omai-engine/agents'
 * import { bernoulliBandit } from 'omai-engine/environments'
 * const env = bernoulliBandit.create({ probs: [0.25, 0.75] })
 * runBandit(env, ucb1(env), { pulls: 2 }).regret // => [0.5, 0.5]
 * ```
 */
export function runBandit<G, S, O, L, Q, LC, QC>(
  env: Env<S, O, number>,
  agent: ObservableAgent<G, O, number, L, Q, LC, QC>,
  options?: { readonly pulls?: number; readonly seed?: number; readonly key?: Key } & TraceTarget,
): BanditRun<G> & { readonly observed: AgentObserved<L, Q, LC, QC> }
export function runBandit<G, S, O>(
  env: Env<S, O, number>,
  agent: Agent<G, O, number>,
  options?: { readonly pulls?: number; readonly seed?: number; readonly key?: Key } & TraceTarget,
): BanditRun<G>
export function runBandit<G, S, O>(
  env: Env<S, O, number>,
  agent: Agent<G, O, number>,
  options: { readonly pulls?: number; readonly seed?: number; readonly key?: Key } & TraceTarget = {},
): BanditRun<G> & { readonly observed?: Readonly<Record<string, unknown>> } {
  checkOptions('runBandit', options, {
    pulls: 'number',
    seed: 'number',
    key: 'any',
    tracer: 'any',
    policy: 'any',
    parent: 'any',
  })
  const pulls = options.pulls ?? env.spec.maxEpisodeSteps ?? 1000
  const { tracer, policy, parent } = options
  const algorithm = banditAlgorithm(env, agent, { pulls })
  // The run resolves a missing key (key(seed), seed 0 by default).
  const settings = {
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.seed === undefined ? {} : { seed: options.seed }),
    maxSteps: pulls,
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
  }
  const { recording } = agent
  const result =
    recording === undefined
      ? { ...runAlgorithm(algorithm, settings), observed: {} }
      : recordedRun(algorithm, recording.table, recording.logs, settings)
  const { state } = result
  return {
    // An observable agent with nothing switched on has an empty record of it, as its type says.
    ...('withObservables' in agent ? { observed: result.observed } : {}),
    agent: state.agent,
    actions: [...state.actions],
    rewards: [...state.rewards],
    regret: [...state.regret],
  }
}
