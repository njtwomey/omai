/**
 * Tabular distributional policy evaluation: the distribution of the return of every state-action pair, learned from
 * transitions instead of only its mean (Bellemare, Dabney and Munos 2017; Dabney et al. 2018). `quantileTd` keeps a set of
 * quantile locations per pair and moves each one by the quantile-regression step towards the sampled targets
 * `r + gamma z` of the next pair's distribution; `categoricalTd` keeps probabilities on fixed atoms and mixes them
 * towards the categorical projection of that target. `returnDistribution` reads a pair's distribution back (mean, CDF,
 * quantile), `returnDistributionDistance` is the 1-Wasserstein distance between two of them, and
 * `exactReturnDistribution` computes the true distributions of a small acyclic process to score the learners against.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { wasserstein1d } from '../optim/index.ts'
import { foldIn, uniform } from '../random/index.ts'
import {
  type AgentChannels,
  type Decision,
  type EnvModel,
  type LearnReport,
  type ObservableAgent,
  observableAgent,
  type PerStep,
  type Transition,
} from '../rl/index.ts'
import { add, arange, div, fromStorage, fromVector, full, item, type Tensor, toFlat, zeros } from '../tensor/index.ts'
import {
  type ChannelTable,
  type RealSteps,
  type Step,
  type Steps,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import {
  filled,
  type StepSize,
  stepSizeAt,
  type TabularCodingOptions,
  type TabularEnvLike,
  tabularCoding,
} from './_tabular.ts'
import { categoricalProjection, categoricalSupport } from './distributional.ts'
import type { TabularState } from './tabular.ts'

// ---------------------------------------------------------------------------------------- a discrete distribution

/** A distribution of a return on finitely many values: its support in increasing order and the mass at each. */
export interface ReturnDistribution {
  /** The support, increasing and without repeats. */
  readonly values: readonly number[]
  /** The mass at each value (non-negative, summing to 1). */
  readonly probabilities: readonly number[]
  /** The mean. */
  mean(): number
  /** The probability of a return of at most `x`. */
  cdf(x: number): number
  /** The smallest value whose cumulative probability reaches `tau` (the smallest value for `tau` of 0). */
  quantile(tau: number): number
}

/**
 * A return distribution from values and their masses: sorted, equal values merged and zero masses dropped.
 *
 * @param values - The values, in any order.
 * @param probabilities - Their masses, non-negative.
 * @returns The distribution with its mean, CDF and quantile function.
 * @throws OmaiError with code `shape` for lists of different lengths or none, and `value` for a negative or non-finite mass or value.
 * @concept distributional-rl
 * @index function Return distribution built from values and their masses.
 * @example
 * ```ts
 * import { returnDistributionFrom } from 'omai-engine/agents'
 * const d = returnDistributionFrom([3, 1, 1], [0.5, 0.25, 0.25])
 * [d.values, d.probabilities, d.mean(), d.cdf(2), d.quantile(0.6)] // => [[1, 3], [0.5, 0.5], 2, 0.5, 3]
 * ```
 */
export function returnDistributionFrom(
  values: readonly number[],
  probabilities: readonly number[],
): ReturnDistribution {
  if (values.length !== probabilities.length || values.length === 0)
    throw new OmaiError('shape', 'returnDistributionFrom: need as many masses as values, and at least one')
  const merged = new Map<number, number>()
  for (const [i, v] of values.entries()) {
    const p = probabilities[i] ?? 0
    if (!Number.isFinite(v) || !(p >= 0) || !Number.isFinite(p))
      throw new OmaiError('value', 'returnDistributionFrom: values must be finite and masses finite and non-negative')
    if (p > 0) merged.set(v, (merged.get(v) ?? 0) + p)
  }
  const sorted = [...merged.entries()].sort((a, b) => a[0] - b[0])
  const vs = sorted.map(([v]) => v)
  const ps = sorted.map(([, p]) => p)
  const cdf = (x: number): number => {
    let c = 0
    for (const [i, v] of vs.entries()) if (v <= x) c += ps[i] ?? 0
    return c
  }
  return {
    values: vs,
    probabilities: ps,
    mean: () => vs.reduce((s, v, i) => s + v * (ps[i] ?? 0), 0),
    cdf,
    quantile: (tau) => {
      let c = 0
      for (const [i, v] of vs.entries()) {
        c += ps[i] ?? 0
        if (c >= tau - 1e-12) return v
      }
      return vs[vs.length - 1] ?? Number.NaN
    },
  }
}

/**
 * The 1-Wasserstein distance between two return distributions: the area between their CDFs.
 *
 * @param a - A distribution.
 * @param b - Another.
 * @returns The distance.
 * @concept distributional-rl
 * @index function 1-Wasserstein distance between two return distributions.
 * @example
 * ```ts
 * import { returnDistributionDistance, returnDistributionFrom } from 'omai-engine/agents'
 * returnDistributionDistance(returnDistributionFrom([0, 2], [0.5, 0.5]), returnDistributionFrom([1], [1])) // => 1
 * ```
 */
export function returnDistributionDistance(a: ReturnDistribution, b: ReturnDistribution): number {
  return item(wasserstein1d(a.values, b.values, { uWeights: a.probabilities, vWeights: b.probabilities }))
}

// ------------------------------------------------------------------------------------------------------ the agents

/** The state of {@link quantileTd} and {@link categoricalTd}: the means as a table, and the distribution of every pair. */
export interface DistributionalTdState extends TabularState {
  readonly kind: 'quantile' | 'categorical'
  /** Entries per pair. */
  readonly size: number
  /** The quantile levels (quantile TD) or the atoms (categorical TD). */
  readonly grid: readonly number[]
  /** The probability each quantile stands for (empty for categorical TD). */
  readonly mass: readonly number[]
  /** Per pair, `size` entries: quantile locations or atom probabilities (`theta[(s * nActions + a) * size + j]`). */
  readonly theta: Float64Array
}

/** What both agents share. */
interface DistributionalTdOptions<O> extends TabularCodingOptions<O> {
  /** Step size (default 0.1): a constant, `'sample-average'` or a function of the pair's visit count. */
  readonly alpha?: StepSize
  /** Discount (default 1). */
  readonly gamma?: number
  /**
   * The policy whose returns are learned: the probabilities of the actions in a state index (default uniform). It
   * chooses the actions of the agent too unless `behaviour` is given.
   */
  readonly policy?: (state: number) => readonly number[]
  /** The probabilities of the actions the agent takes (default `policy`). Learning is valid for any behaviour. */
  readonly behaviour?: (state: number) => readonly number[]
  /** The return every pair starts at, as a point mass (default 0). */
  readonly initialValue?: number
}

/** Options of {@link quantileTd}. */
export interface QuantileTdOptions<O> extends DistributionalTdOptions<O> {
  /** The quantile levels in (0, 1), or their number for the midpoints `(2 i + 1) / (2 n)` (default 32). */
  readonly levels?: number | readonly number[]
}

/** Options of {@link categoricalTd}. */
export interface CategoricalTdOptions<O> extends DistributionalTdOptions<O> {
  /** The number of atoms (default 51). */
  readonly atoms?: number
  /** The smallest atom (default -10). */
  readonly vMin?: number
  /** The largest atom (default 10). */
  readonly vMax?: number
}

const sampleIndex = (probabilities: readonly number[], u: number): number => {
  let c = 0
  for (const [i, p] of probabilities.entries()) {
    c += p
    if (c > u) return i
  }
  return probabilities.length - 1
}

function checkedProbabilities(p: readonly number[], nA: number, who: string): readonly number[] {
  const total = p.reduce((a, b) => a + b, 0)
  if (p.length !== nA || p.some((x) => !(x >= 0)) || Math.abs(total - 1) > 1e-9)
    throw new OmaiError('value', `${who}: the policy must give ${nA} non-negative probabilities that sum to 1`)
  return p
}

/** The mass each quantile level stands for: the width of the interval of probabilities closest to it. */
function levelMasses(levels: readonly number[]): number[] {
  const edges = [0, ...levels.slice(1).map((t, i) => (t + (levels[i] ?? 0)) / 2), 1]
  return levels.map((_, i) => (edges[i + 1] ?? 1) - (edges[i] ?? 0))
}

/** The distribution of a pair, read from a state. */
function readPair(state: DistributionalTdState, i: number): ReturnDistribution {
  const row = Array.from(state.theta.subarray(i * state.size, (i + 1) * state.size))
  if (state.kind === 'categorical') return returnDistributionFrom(state.grid, row)
  const values = row.slice().sort((a, b) => a - b)
  return returnDistributionFrom(values, state.mass)
}

/**
 * The distribution of the return of an action in a state, as learned by {@link quantileTd} or {@link categoricalTd}.
 *
 * @param state - The agent's state.
 * @param s - The state index (the row the observation codes to).
 * @param a - The action.
 * @returns The distribution, with its mean, CDF and quantile function.
 * @throws OmaiError with code `value` for a pair outside the table.
 * @concept distributional-rl
 * @index function Learned return distribution of a state-action pair.
 * @example
 * ```ts
 * import { quantileTd, returnDistribution } from 'omai-engine/agents'
 * import { randomWalk } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = randomWalk.create({ n: 5 })
 * const s = quantileTd(env, { levels: 4 }).init(key(0))
 * returnDistribution(s, 2, 1).values // => [0]
 * ```
 */
export function returnDistribution(state: DistributionalTdState, s: number, a: number): ReturnDistribution {
  if (!(Number.isInteger(s) && s >= 0 && s < state.nStates && Number.isInteger(a) && a >= 0 && a < state.nActions))
    throw new OmaiError('value', `returnDistribution: state ${s} and action ${a} are outside the table`)
  return readPair(state, s * state.nActions + a)
}

/** What a learning step of {@link quantileTd} or {@link categoricalTd} can report beside the distributions. */
export interface DistributionalTdLearnChannels {
  readonly 'learn/td-error': RealSteps
  readonly 'learn/values': TensorSteps
}

/** What a learning step of {@link quantileTd} can report: DistributionalTd's and every pair's quantiles. */
export interface QuantileTdLearnChannels extends DistributionalTdLearnChannels {
  readonly 'learn/quantiles': TensorSteps
}

/** What a learning step of {@link categoricalTd} can report: DistributionalTd's and every pair's probabilities. */
export interface CategoricalTdLearnChannels extends DistributionalTdLearnChannels {
  readonly 'learn/atom-probabilities': TensorSteps
}

/** What lies behind an action of {@link quantileTd} or {@link categoricalTd}, beside the distributions. */
export interface DistributionalTdActChannels {
  readonly 'act/probabilities': TensorSteps
  readonly 'act/values': TensorSteps
}

/** What lies behind an action of {@link quantileTd}: the quantiles of each action in the state. */
export interface QuantileTdActChannels extends DistributionalTdActChannels {
  readonly 'act/quantiles': TensorSteps
}

/** What lies behind an action of {@link categoricalTd}: the atoms and each action's probabilities on them. */
export interface CategoricalTdActChannels extends DistributionalTdActChannels {
  readonly 'act/atoms': TensorSteps
  readonly 'act/atom-probabilities': TensorSteps
}

const learnChannels: ChannelTable<DistributionalTdLearnChannels> = {
  'learn/td-error': stepChannels.real('target mean minus the mean of the pair before the update'),
  'learn/values': stepChannels.float64("the mean of every pair's distribution", 'states', 'actions'),
}

const actChannels: ChannelTable<DistributionalTdActChannels> = {
  'act/probabilities': stepChannels.float64('the probability of each action under the behaviour policy', 'actions'),
  'act/values': stepChannels.float64("the mean of each action's distribution in the state", 'actions'),
}

interface Learner<O, L, Q> {
  readonly name: string
  readonly kind: 'quantile' | 'categorical'
  readonly channels: AgentChannels<L, Q>
  /** The learn channels of a step: the shared ones and the table of every pair's row. */
  report(values: LearnReport<DistributionalTdLearnChannels>, rows: () => Tensor<'float64'>): LearnReport<L>
  /** The act channels of a decision: the shared ones and the rows of the state's actions. */
  behind(
    step: Steps,
    values: Decision<number, DistributionalTdActChannels>['channels'],
    rows: Step<Tensor<'float64'>>,
  ): Decision<number, Q>['channels']
  readonly config: Json
  readonly grid: readonly number[]
  readonly mass: readonly number[]
  /** A fresh row of a pair. */
  readonly start: (value: number) => readonly number[]
  /** The row after one update with step `step`, given the next pairs' rows and their weights (none at a terminal). */
  update(
    row: Float64Array,
    reward: number,
    next: readonly { readonly weight: number; readonly row: Float64Array }[],
    step: number,
  ): number[]
  readonly options: DistributionalTdOptions<O>
}

function distributionalAgent<O, L extends PerStep<L>, Q extends PerStep<Q>>(
  env: TabularEnvLike<O>,
  learner: Learner<O, L, Q>,
): ObservableAgent<DistributionalTdState, O, number, L, Q> {
  const o = learner.options
  const coding = tabularCoding(env, o, learner.name)
  const { nStates: nS, nActions: nA } = coding
  const size = learner.grid.length
  const gamma = o.gamma ?? 1
  const alpha = o.alpha ?? 0.1
  const policy = (s: number): readonly number[] =>
    o.policy === undefined ? toFlat(full([nA], 1 / nA)) : checkedProbabilities(o.policy(s), nA, learner.name)
  const behaviour =
    o.behaviour === undefined ? policy : (s: number) => checkedProbabilities(o.behaviour?.(s) ?? [], nA, learner.name)
  const check = (code: number): number => {
    if (!(Number.isInteger(code) && code >= 0 && code < nS))
      throw new OmaiError('value', `${learner.name}: state index ${code} is outside [0, ${nS})`)
    return code
  }
  const meanOfRow = (state: DistributionalTdState, i: number): number => readPair(state, i).mean()
  return observableAgent<DistributionalTdState, O, number, L, Q>({
    name: learner.name,
    config: {
      nStates: nS,
      nActions: nA,
      gamma,
      alpha: typeof alpha === 'function' ? 'schedule' : alpha,
      initialValue: o.initialValue ?? 0,
      ...(learner.config as Record<string, Json>),
    },
    metrics: { tdError: { description: 'target mean minus the mean of the pair before the update' } },
    init: () => {
      const row = learner.start(o.initialValue ?? 0)
      const theta = new Float64Array(nS * nA * size)
      for (let i = 0; i < nS * nA; i++) theta.set(row, i * size)
      const base: DistributionalTdState = {
        nStates: nS,
        nActions: nA,
        Q: filled(nS * nA, 0),
        visits: new Float64Array(nS * nA),
        steps: 0,
        episodes: 0,
        tdError: 0,
        kind: learner.kind,
        size,
        grid: learner.grid,
        mass: learner.mass,
        theta,
      }
      return { ...base, Q: filled(nS * nA, readPair(base, 0).mean()) }
    },
    channels: learner.channels,
    decide: (s, observation, k, step) => {
      const code = step('state', () => check(coding.encode(observation)))
      const probabilities = step('probabilities', () => behaviour(code()))
      const rows = step('rows', () =>
        fromStorage(s.theta.slice(code() * nA * size, (code() + 1) * nA * size), [nA, size], 'float64'),
      )
      return {
        action: step('action', () => sampleIndex(probabilities(), uniform(foldIn(k, 0), []).data[0] ?? 0)),
        channels: learner.behind(
          step,
          {
            'act/probabilities': step('act/probabilities', () => fromVector(probabilities())),
            'act/values': step('act/values', () => fromVector(s.Q.slice(code() * nA, (code() + 1) * nA))),
          },
          rows,
        ),
      }
    },
    report: (s) =>
      learner.report(
        {
          'learn/td-error': () => s.tdError,
          'learn/values': () => fromStorage(s.Q.slice(), [nS, nA], 'float64'),
        },
        () => fromStorage(s.theta.slice(), [nS, nA, size], 'float64'),
      ),
    greedy: (s, observation) => {
      const code = check(coding.encode(observation))
      let best = 0
      for (let a = 1; a < nA; a++) if ((s.Q[code * nA + a] ?? 0) > (s.Q[code * nA + best] ?? 0)) best = a
      return best
    },
    learn: (s, t: Transition<O, number>) => {
      const from = check(coding.encode(t.observation))
      const to = check(coding.encode(t.nextObservation))
      const i = from * nA + t.action
      const visits = (s.visits[i] ?? 0) + 1
      const weights = policy(to)
      const next = t.terminated
        ? []
        : weights.flatMap((weight, a) =>
            weight > 0 ? [{ weight, row: s.theta.subarray((to * nA + a) * size, (to * nA + a + 1) * size) }] : [],
          )
      const before = meanOfRow(s, i)
      const targetMean =
        t.reward + (t.terminated ? 0 : gamma * weights.reduce((acc, w, a) => acc + w * (s.Q[to * nA + a] ?? 0), 0))
      const row = learner.update(s.theta.subarray(i * size, (i + 1) * size), t.reward, next, stepSizeAt(alpha, visits))
      const theta = s.theta.slice()
      theta.set(row, i * size)
      const moved: DistributionalTdState = { ...s, theta }
      const Q = s.Q.slice()
      Q[i] = meanOfRow(moved, i)
      const counts = s.visits.slice()
      counts[i] = visits
      return {
        ...moved,
        Q,
        visits: counts,
        steps: s.steps + 1,
        episodes: s.episodes + (t.terminated || t.truncated ? 1 : 0),
        tdError: targetMean - before,
      }
    },
    stats: (s) => ({ tdError: s.tdError }),
  })
}

/**
 * Quantile TD (Dabney et al. 2018, tabular): every state-action pair keeps `n` quantile locations of its return. After a
 * transition with reward `r` into a next state whose actions have probability `w(a')` under the policy, each location
 * moves by `alpha (tau_i - sum w(a') p_j [r + gamma theta_j(s', a') < theta_i])`: the stochastic step on the
 * quantile (pinball) loss against every sampled target. At a terminal transition the target is `r`. With the policy that
 * the agent follows this evaluates it, and `returnDistribution` reads each pair back.
 *
 * @param env - The environment (discrete actions; discrete or tuple-of-discrete observations, or give `encode`).
 * @param options - Levels, step size, discount, the evaluated and the behaviour policy, initial value and the coding.
 * @returns The agent, whose `Q` is the mean of each pair's distribution.
 * @throws OmaiError with code `value` for levels outside (0, 1) or not increasing.
 * @concept distributional-rl
 * @index agent Tabular quantile TD: the return distribution of every state-action pair.
 * @example
 * ```ts
 * import { quantileTd, returnDistribution } from 'omai-engine/agents'
 * import { randomWalk } from 'omai-engine/environments'
 * import { trainAgent } from 'omai-engine/rl'
 * const env = randomWalk.create({ n: 3 })
 * const agent = quantileTd(env, { levels: 4, alpha: 0.05, gamma: 1 })
 * const run = trainAgent(env, agent, { episodes: 400, seed: 0, checkpoints: false })
 * returnDistribution(run.agent, 1, 0).quantile(0.5) < returnDistribution(run.agent, 1, 1).quantile(0.5) // => true
 * ```
 */
export function quantileTd<O>(
  env: TabularEnvLike<O>,
  options: QuantileTdOptions<O> = {},
): ObservableAgent<DistributionalTdState, O, number, QuantileTdLearnChannels, QuantileTdActChannels> {
  checkOptions('quantileTd', options, {
    levels: 'any',
    alpha: 'any',
    gamma: 'number',
    policy: 'any',
    behaviour: 'any',
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const n = options.levels ?? 32
  const levels: readonly number[] = typeof n === 'number' ? toFlat(div(add(arange(n), 0.5), n)) : n
  if (levels.length === 0 || levels.some((t, i) => !(t > 0 && t < 1) || (i > 0 && !(t > (levels[i - 1] ?? 0)))))
    throw new OmaiError('value', 'quantileTd: the levels must increase within (0, 1)')
  const mass = levelMasses(levels)
  return distributionalAgent<O, QuantileTdLearnChannels, QuantileTdActChannels>(env, {
    name: 'quantileTd',
    kind: 'quantile',
    channels: {
      learn: {
        ...learnChannels,
        'learn/quantiles': stepChannels.float64(
          "every pair's quantile locations, as stored",
          'states',
          'actions',
          'quantiles',
        ),
      },
      act: {
        ...actChannels,
        'act/quantiles': stepChannels.float64(
          "each action's quantile locations in the state, as stored",
          'actions',
          'quantiles',
        ),
      },
    },
    report: (values, rows) => ({ ...values, 'learn/quantiles': rows }),
    behind: (step, values, rows) => ({ ...values, 'act/quantiles': step('act/quantiles', rows) }),
    config: { levels: levels.length },
    grid: levels,
    mass,
    start: (value) => toFlat(full([levels.length], value)),
    options,
    update: (row, reward, next, step) => {
      const gamma = options.gamma ?? 1
      // The sampled targets with their weights: r at a terminal, else r + gamma theta_j of each next pair.
      const targets: number[] = []
      const weights: number[] = []
      if (next.length === 0) {
        targets.push(reward)
        weights.push(1)
      }
      for (const { weight, row: nextRow } of next)
        for (const [j, q] of nextRow.entries()) {
          targets.push(reward + gamma * q)
          weights.push(weight * (mass[j] ?? 0))
        }
      return Array.from(row, (q, i) => {
        let below = 0
        for (const [j, y] of targets.entries()) if (y < q) below += weights[j] ?? 0
        return q + step * ((levels[i] ?? 0) - below)
      })
    },
  })
}

/**
 * Categorical TD (the C51 update of Bellemare et al. 2017, tabular, for a fixed policy): every pair keeps probabilities on
 * fixed atoms. After a transition the pair's probabilities mix towards the categorical projection of `r + gamma Z(s', a')`
 * (averaged over the policy's next actions; the point mass at `r` at a terminal transition), with weight `alpha`.
 * Returns beyond the support are clipped to its ends.
 *
 * @param env - The environment (discrete actions; discrete or tuple-of-discrete observations, or give `encode`).
 * @param options - Atoms and their range, step size, discount, the evaluated and the behaviour policy and the coding.
 * @returns The agent, whose `Q` is the mean of each pair's distribution.
 * @throws OmaiError with code `value` for fewer than two atoms or an empty range.
 * @concept distributional-rl
 * @index agent Tabular categorical TD: return distributions on fixed atoms.
 * @example
 * ```ts
 * import { categoricalTd, returnDistribution } from 'omai-engine/agents'
 * import { randomWalk } from 'omai-engine/environments'
 * import { trainAgent } from 'omai-engine/rl'
 * const env = randomWalk.create({ n: 3 })
 * const agent = categoricalTd(env, { atoms: 5, vMin: 0, vMax: 1, alpha: 0.05, gamma: 1 })
 * const run = trainAgent(env, agent, { episodes: 400, seed: 0, checkpoints: false })
 * returnDistribution(run.agent, 1, 0).mean() < returnDistribution(run.agent, 1, 1).mean() // => true
 * ```
 */
export function categoricalTd<O>(
  env: TabularEnvLike<O>,
  options: CategoricalTdOptions<O> = {},
): ObservableAgent<DistributionalTdState, O, number, CategoricalTdLearnChannels, CategoricalTdActChannels> {
  checkOptions('categoricalTd', options, {
    atoms: 'number',
    vMin: 'number',
    vMax: 'number',
    alpha: 'any',
    gamma: 'number',
    policy: 'any',
    behaviour: 'any',
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const atoms = options.atoms ?? 51
  const vMin = options.vMin ?? -10
  const vMax = options.vMax ?? 10
  const grid = categoricalSupport(vMin, vMax, atoms)
  const gamma = options.gamma ?? 1
  const point = (value: number): number[] => {
    const unit = toFlat(zeros([atoms]))
    unit[0] = 1
    return categoricalProjection([unit], [value], [0], vMin, vMax)[0] ?? unit
  }
  return distributionalAgent<O, CategoricalTdLearnChannels, CategoricalTdActChannels>(env, {
    name: 'categoricalTd',
    kind: 'categorical',
    channels: {
      learn: {
        ...learnChannels,
        'learn/atom-probabilities': stepChannels.float64(
          "every pair's probabilities on the atoms",
          'states',
          'actions',
          'atoms',
        ),
      },
      act: {
        ...actChannels,
        'act/atoms': stepChannels.float64('the returns the probabilities sit on', 'atoms'),
        'act/atom-probabilities': stepChannels.float64(
          "each action's probabilities on the atoms in the state",
          'actions',
          'atoms',
        ),
      },
    },
    report: (values, rows) => ({ ...values, 'learn/atom-probabilities': rows }),
    behind: (step, values, rows) => ({
      ...values,
      'act/atoms': step('act/atoms', () => fromVector(grid)),
      'act/atom-probabilities': step('act/atom-probabilities', rows),
    }),
    config: { atoms, vMin, vMax },
    grid,
    mass: [],
    start: point,
    options,
    update: (row, reward, next, step) => {
      let target = toFlat(zeros([atoms]))
      if (next.length === 0) target = point(reward)
      else
        for (const { weight, row: nextRow } of next) {
          const projected = categoricalProjection([Array.from(nextRow)], [reward], [gamma], vMin, vMax)[0] ?? []
          target = target.map((x, j) => x + weight * (projected[j] ?? 0))
        }
      return Array.from(row, (p, j) => (1 - step) * p + step * (target[j] ?? 0))
    },
  })
}

// ------------------------------------------------------------------------------------------------ the exact answer

/** Options of {@link exactReturnDistribution}. */
export interface ExactReturnOptions {
  /** The discount (default 1). */
  readonly gamma?: number
  /** The most values one distribution may hold before the enumeration gives up (default 100000). */
  readonly maxSupport?: number
}

/**
 * The exact return distribution of every state-action pair of a small finite process under a policy, by enumerating the
 * outcomes of its model: `Z(s, a)` is the mixture over the outcomes of `reward + gamma Z(s')`, and `Z(s')` the mixture of
 * `Z(s', a')` over the policy. It is the truth that {@link quantileTd} and {@link categoricalTd} are scored against.
 *
 * @param env - An environment with a `model` over integer states and actions.
 * @param policy - The action probabilities in each state index, as a table or a function.
 * @param options - The discount and the size limit.
 * @returns `result[s][a]`: the distribution of the return of taking `a` in `s` and then following the policy.
 * @throws OmaiError with code `value` when the environment has no model, the policy is not a distribution in every state, the policy can reach a state again (the return distribution of a cycle has no finite support) or a distribution grows past `maxSupport`.
 * @concept distributional-rl
 * @index function Exact return distributions of a small acyclic process under a policy.
 * @example
 * ```ts
 * import { exactReturnDistribution } from 'omai-engine/agents'
 * import { tabularEnv } from 'omai-engine/rl'
 * import { scene } from 'omai-engine/scene'
 * const coin = (s: number) =>
 *   s === 0
 *     ? [{ probability: 1, state: 1, reward: 1, terminated: false }]
 *     : [
 *         { probability: 0.5, state: 1, reward: 0, terminated: true },
 *         { probability: 0.5, state: 1, reward: 2, terminated: true },
 *       ]
 * const env = tabularEnv({
 *   id: 'Coin-v0', description: 'a coin after a step', nStates: 2, nActions: 1, initial: [1, 0],
 *   render: () => scene(1, 1, []), transitions: coin,
 * })
 * const z = exactReturnDistribution(env, () => [1])
 * [z[0]?.[0]?.values, z[0]?.[0]?.probabilities] // => [[1, 3], [0.5, 0.5]]
 * ```
 */
export function exactReturnDistribution(
  env: { readonly model?: EnvModel<number, number> },
  policy: readonly (readonly number[])[] | ((state: number) => readonly number[]),
  options: ExactReturnOptions = {},
): ReturnDistribution[][] {
  const model = env.model
  if (model === undefined) throw new OmaiError('value', 'exactReturnDistribution: the environment has no model')
  const gamma = options.gamma ?? 1
  const limit = options.maxSupport ?? 100_000
  const nA = model.actions.length
  const probabilities = (s: number): readonly number[] =>
    checkedProbabilities(typeof policy === 'function' ? policy(s) : (policy[s] ?? []), nA, 'exactReturnDistribution')
  const state = (s: number): number => model.states[s] ?? s
  type Dist = Map<number, number>
  const pairs = new Map<number, Dist>()
  const states = new Map<number, Dist>()
  const onPath = new Set<number>()
  const add = (into: Dist, value: number, mass: number): void => {
    // Equal up to rounding values are one value: the key is the value to 9 places.
    const key = Math.round(value * 1e9) / 1e9
    into.set(key, (into.get(key) ?? 0) + mass)
    if (into.size > limit)
      throw new OmaiError('value', `exactReturnDistribution: a distribution has more than ${limit} values`)
  }
  const ofState = (s: number): Dist => {
    const known = states.get(s)
    if (known !== undefined) return known
    if (onPath.has(s))
      throw new OmaiError(
        'value',
        `exactReturnDistribution: the policy can return to state ${s}: the process has a cycle`,
      )
    onPath.add(s)
    const mixture: Dist = new Map()
    for (const [a, w] of probabilities(s).entries())
      if (w > 0) for (const [v, p] of ofPair(s, a)) add(mixture, v, w * p)
    onPath.delete(s)
    states.set(s, mixture)
    return mixture
  }
  const ofPair = (s: number, a: number): Dist => {
    const i = s * nA + a
    const known = pairs.get(i)
    if (known !== undefined) return known
    const dist: Dist = new Map()
    for (const o of model.transitions(state(s), model.actions[a] as number)) {
      if (o.terminated) add(dist, o.reward, o.probability)
      else for (const [v, p] of ofState(model.stateIndex(o.state))) add(dist, o.reward + gamma * v, o.probability * p)
    }
    pairs.set(i, dist)
    return dist
  }
  return model.states.map((_, s) =>
    model.actions.map((_a, a) => {
      const dist = ofPair(s, a)
      return returnDistributionFrom([...dist.keys()], [...dist.values()])
    }),
  )
}
