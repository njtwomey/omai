/**
 * Tabular reinforcement learning after Sutton and Barto, for environments small enough to keep a value per state or
 * state-action pair. TD control (Q-learning, SARSA, expected SARSA, n-step SARSA, SARSA(lambda) and double Q-learning),
 * Monte Carlo control, the planning learners Dyna-Q and prioritised sweeping, and TD(0), n-step TD and TD(lambda)
 * prediction of a fixed policy's values; helpers read the learnt tables back as value, action-value and greedy-policy grids for
 * figures. Every agent has typed, opt-in channels (`withObservables`): the tables and errors a step leaves, and behind
 * each action the state it was coded to and the values, probabilities and exploration it was drawn from.
 */

import { argmaxOf, heap, type Json, maxOf, OmaiError } from '../base/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key, key as makeKey, uniform } from '../random/index.ts'
import {
  type Agent,
  epsilonGreedyProbabilities,
  type LearnReport,
  type ObservableAgent,
  observableAgent,
  type PerStep,
  type Policy,
  type TabularState,
  type Transition,
} from '../rl/index.ts'
import { fromVector, full } from '../tensor/index.ts'
import { type ChannelTable, type CountSteps, type RealSteps, stepChannels, type TensorSteps } from '../trace/index.ts'
import { checkRanges } from './_options.ts'
import {
  countTensor,
  epsilonGreedyRow,
  epsilonGreedyValue,
  explores,
  filled,
  maxAmong,
  type Rate,
  randomIndex,
  rateAt,
  row,
  type StepSize,
  stepSizeAt,
  type TabularCoding,
  type TabularCodingOptions,
  type TabularEnvLike,
  tableTensor,
  tabularCoding,
  unit,
  type WorkingTables,
  withEntry,
  workingTables,
  writeTables,
} from './_tabular.ts'

// The state and the readers of its tables live in `rl`, below `learn`; they are part of this domain's surface too.
export { greedyTable, qTable, type TabularState, valueTable } from '../rl/index.ts'

// ------------------------------------------------------------------------------------------------ shared machinery

/** Options shared by the tabular control agents. */
export interface TabularOptions<O> extends TabularCodingOptions<O> {
  /** Step size: a constant (default 0.1), `'sample-average'` (`1 / n(s, a)`) or a function of the visit count. */
  readonly alpha?: StepSize
  /** Discount (default 0.99). */
  readonly gamma?: number
  /** Exploration rate of the epsilon-greedy behaviour: a constant (default 0.1) or a schedule. */
  readonly epsilon?: Rate
  /** What the epsilon schedule counts: learning steps (default) or finished episodes. */
  readonly epsilonUnit?: 'steps' | 'episodes'
  /** Initial action values (default 0; large values give optimistic exploration). */
  readonly initialValue?: number
  /**
   * The actions allowed in a state, by its state index (default all of them). The behaviour policy, the greedy action
   * and every maximum or expectation over next actions that the update bootstraps from stay among them; a state with an
   * empty list has nothing to bootstrap from (a terminal state). The table still has a column for every action of the
   * environment.
   */
  readonly legalActions?: (state: number) => readonly number[]
}

/** A transition with its observations replaced by state indices. */
interface Coded {
  readonly s: number
  readonly a: number
  readonly r: number
  readonly s2: number
  readonly terminated: boolean
  readonly truncated: boolean
}

/** What the factories pass to an agent's update. */
interface Context {
  readonly nA: number
  readonly gamma: number
  readonly alpha: StepSize
  /** The behaviour epsilon at the state's current count. */
  readonly epsilon: number
  /** The actions allowed in a state, when the agent restricts them. */
  readonly legal?: (state: number) => readonly number[]
}

const GREEDY_KEY: Key = makeKey(0x67726565)

const stepSizeConfig = (alpha: StepSize): Json => (typeof alpha === 'function' ? 'schedule' : alpha)
const rateConfig = (rate: Rate): Json => (typeof rate === 'number' ? rate : 'schedule')

/**
 * One step-size update of `Q[i]` towards `target` (counting a visit when `real`), in place on the working tables of the
 * update (the first write takes the copies); the TD error `target - Q[i]`.
 */
function towards(w: WorkingTables, i: number, target: number, alpha: StepSize, real = true): number {
  writeTables(w)
  const n = (w.visits[i] ?? 0) + (real ? 1 : 0)
  const q = w.Q[i] ?? 0
  const delta = target - q
  w.Q[i] = q + stepSizeAt(alpha, Math.max(n, 1)) * delta
  if (real) w.visits[i] = n
  return delta
}

/** The greedy value `max_a Q(s, a)` of a row. */
const best = (Q: Float64Array, s: number, nA: number): number => maxOf(row(Q, s, nA))

/** The greedy value of a row among the actions the context allows there. */
const bestAt = (Q: Float64Array, s: number, c: Context): number =>
  c.legal === undefined ? best(Q, s, c.nA) : maxAmong(Q, s, c.nA, c.legal(s))

/** The value of a row under the epsilon-greedy policy (the context's epsilon unless given) among the allowed actions. */
const policyValueAt = (Q: Float64Array, s: number, c: Context, epsilon: number = c.epsilon): number =>
  epsilonGreedyValue(Q, s, c.nA, epsilon, c.legal?.(s))

/** The maximising action of a row among the allowed ones (the first maximiser). */
const argmaxAt = (Q: Float64Array, s: number, c: Context): number => {
  if (c.legal === undefined) return argmaxOf(row(Q, s, c.nA))
  const legal = c.legal(s)
  const top = maxAmong(Q, s, c.nA, legal)
  return legal.find((a) => (Q[s * c.nA + a] ?? -Infinity) === top) ?? 0
}

/** What a learning step of a tabular control agent can report. */
export interface TabularLearnChannels {
  readonly 'learn/q-values': TensorSteps<'float64'>
  readonly 'learn/visits': TensorSteps<'int32'>
  readonly 'learn/td-error': RealSteps
  readonly 'learn/epsilon': RealSteps
}

const tabularLearnChannels: ChannelTable<TabularLearnChannels> = {
  'learn/q-values': stepChannels.float64('the value of every action in every state', 'states', 'actions'),
  'learn/visits': stepChannels.int32('the real updates of every state-action pair so far', 'states', 'actions'),
  'learn/td-error': stepChannels.real('TD error of the last update (of an earlier step while one waits)'),
  'learn/epsilon': stepChannels.real('exploration rate'),
}

/** What lies behind an action of a tabular control agent. */
export interface TabularActChannels {
  readonly 'act/state': CountSteps
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/probabilities': TensorSteps<'float64'>
  readonly 'act/explored': CountSteps
}

const tabularActChannels: ChannelTable<TabularActChannels> = {
  'act/state': stepChannels.integer('the row of the table the observation is coded to'),
  'act/values': stepChannels.float64('the value of each action in that state', 'actions'),
  'act/probabilities': stepChannels.float64('the probability of each action under the behaviour policy', 'actions'),
  'act/explored': stepChannels.integer('1 for an action drawn at random, 0 for one of largest value'),
}

interface ControlSpec<O, G extends TabularState, L> {
  readonly name: string
  readonly env: TabularEnvLike<O>
  readonly options: TabularOptions<O>
  readonly config?: Readonly<Record<string, Json>>
  readonly metrics?: Agent<G, O, number>['metrics']
  /** Defaults that differ from the shared ones. */
  readonly defaults?: { readonly alpha?: StepSize; readonly epsilon?: Rate }
  extend(base: TabularState): G
  update(state: G, t: Coded, key: Key, ctx: Context): G
  /** Whether the next action is drawn from all the actions whatever their values (exploring starts). */
  startsAnywhere?(state: G): boolean
  stats?(state: G): Readonly<Record<string, number>>
  /** The learn channels, those of every control agent among them. */
  readonly channels: ChannelTable<L>
  /** The learn channels after a step; `shared` reads those of every control agent. */
  report(state: G, shared: LearnReport<TabularLearnChannels>): LearnReport<L>
}

function controlAgent<O, G extends TabularState, L extends PerStep<L>>(
  spec: ControlSpec<O, G, L>,
): ObservableAgent<G, O, number, L, TabularActChannels> {
  const coding: TabularCoding<O> = tabularCoding(spec.env, spec.options, spec.name)
  const { nStates: nS, nActions: nA } = coding
  const o = spec.options
  checkRanges(spec.name, o, { gamma: 'discount', alpha: 'step', epsilon: 'probability' })
  const gamma = o.gamma ?? 0.99
  const alpha = o.alpha ?? spec.defaults?.alpha ?? 0.1
  const epsilon = o.epsilon ?? spec.defaults?.epsilon ?? 0.1
  const byEpisodes = o.epsilonUnit === 'episodes'
  const legalFor = o.legalActions
  const legal =
    legalFor === undefined
      ? undefined
      : (code: number): readonly number[] => {
          const actions = legalFor(code)
          for (const a of actions) {
            if (!(Number.isInteger(a) && a >= 0 && a < nA)) {
              throw new OmaiError('value', `${spec.name}: legal action ${a} of state ${code} is outside [0, ${nA})`)
            }
          }
          return actions
        }
  const ctx = (s: TabularState): Context => ({
    nA,
    gamma,
    alpha,
    epsilon: rateAt(epsilon, byEpisodes ? s.episodes : s.steps),
    ...(legal === undefined ? {} : { legal }),
  })
  const check = (code: number): number => {
    if (!(Number.isInteger(code) && code >= 0 && code < nS)) {
      throw new OmaiError('value', `${spec.name}: state index ${code} is outside [0, ${nS})`)
    }
    return code
  }
  return observableAgent<G, O, number, L, TabularActChannels>({
    name: spec.name,
    config: {
      nStates: nS,
      nActions: nA,
      gamma,
      alpha: stepSizeConfig(alpha),
      epsilon: rateConfig(epsilon),
      initialValue: o.initialValue ?? 0,
      ...(spec.config ?? {}),
    },
    metrics: {
      epsilon: { description: 'exploration rate' },
      tdError: { description: 'TD error of the last update' },
      ...(spec.metrics ?? {}),
    },
    init: () =>
      spec.extend({
        nStates: nS,
        nActions: nA,
        Q: filled(nS * nA, o.initialValue ?? 0),
        visits: new Float64Array(nS * nA),
        steps: 0,
        episodes: 0,
        tdError: 0,
      }),
    channels: { learn: spec.channels, act: tabularActChannels },
    decide: (s, obs, k, step) => {
      const code = check(coding.encode(obs))
      const c = ctx(s)
      const anywhere = spec.startsAnywhere?.(s) === true
      return {
        action: step('action', () =>
          anywhere ? randomIndex(foldIn(k, 3), nA) : epsilonGreedyRow(s.Q, code, nA, c.epsilon, k, legal?.(code)),
        ),
        channels: {
          'act/state': step('act/state', () => code),
          'act/values': step('act/values', () => fromVector(row(s.Q, code, nA))),
          'act/probabilities': step('act/probabilities', () => {
            if (anywhere) return full([nA], 1 / nA)
            const among = legal === undefined ? {} : { legal: legal(code) }
            return fromVector(epsilonGreedyProbabilities(row(s.Q, code, nA), c.epsilon, { ties: 'random', ...among }))
          }),
          'act/explored': step('act/explored', () => Number(anywhere || explores(c.epsilon, k))),
        },
      }
    },
    report: (s) =>
      spec.report(s, {
        'learn/q-values': () => tableTensor(s.Q, nS, nA),
        'learn/visits': () => countTensor(s.visits, nS, nA),
        'learn/td-error': () => s.tdError,
        'learn/epsilon': () => ctx(s).epsilon,
      }),
    greedy: (s, obs) => argmaxAt(s.Q, check(coding.encode(obs)), ctx(s)),
    learn: (s, t: Transition<O, number>, k) => {
      const coded: Coded = {
        s: check(coding.encode(t.observation)),
        a: t.action,
        r: t.reward,
        s2: check(coding.encode(t.nextObservation)),
        terminated: t.terminated,
        truncated: t.truncated,
      }
      const next = spec.update(s, coded, k, ctx(s))
      return { ...next, steps: s.steps + 1, episodes: s.episodes + (t.terminated || t.truncated ? 1 : 0) }
    },
    stats: (s) => ({ epsilon: ctx(s).epsilon, tdError: s.tdError, ...(spec.stats === undefined ? {} : spec.stats(s)) }),
  })
}

// ------------------------------------------------------------------------------------- one-step TD control

/**
 * Q-learning (Watkins 1989; Sutton and Barto, section 6.5): off-policy TD control towards
 * `r + gamma max_a' Q(s', a')` (no bootstrap after termination; bootstrapped after truncation), with an epsilon-greedy
 * behaviour policy (random tie-breaking). The table is `state.Q` (see {@link qTable}).
 *
 * @param env - The environment (discrete actions; discrete or tuple-of-discrete observations, or give `encode`).
 * @param options - Step size, discount, exploration, initial values and the observation coding.
 * @returns The agent.
 * @concept q-learning
 * @index agent Tabular Q-learning; SARSA and Dyna-Q beside it.
 * @example
 * ```ts
 * import { qLearning } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = qLearning(cliffWalking.create(), { alpha: 0.5, gamma: 1 })
 * const s = agent.learn(agent.init(key(0)), { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }, key(1))
 * s.Q[36 * 4] // => -0.5
 * ```
 *
 * @example
 * ```ts
 * import { qLearning } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const agent = qLearning(cliffWalking.create(), { epsilon: 0 }).withObservables({ act: { 'act/probabilities': true } })
 * toFlat(agent.query(agent.init(key(0)), 36, key(1)).observed['act/probabilities']) // => [0.25, 0.25, 0.25, 0.25]
 * ```
 */
export function qLearning<O>(
  env: TabularEnvLike<O>,
  options: TabularOptions<O> = {},
): ObservableAgent<TabularState, O, number, TabularLearnChannels, TabularActChannels> {
  checkOptions('qLearning', options, {
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  return controlAgent<O, TabularState, TabularLearnChannels>({
    name: 'qLearning',
    env,
    options,
    channels: tabularLearnChannels,
    report: (_, shared) => shared,
    extend: (b) => b,
    update: (s, t, _k, c) => {
      const target = t.r + (t.terminated ? 0 : c.gamma * bestAt(s.Q, t.s2, c))
      const w = workingTables(s)
      const delta = towards(w, t.s * c.nA + t.a, target, c.alpha)
      return { ...s, Q: w.Q, visits: w.visits, tdError: delta }
    },
  })
}

/** The state of {@link sarsa}: the table and the transition waiting for its next action. */
export interface SarsaState extends TabularState {
  readonly previous?: { readonly s: number; readonly a: number; readonly r: number; readonly s2: number }
}

/**
 * SARSA (Rummery and Niranjan 1994; Sutton and Barto, section 6.4): on-policy TD control towards
 * `r + gamma Q(s', a')` with the action `a'` the behaviour policy actually takes next. The update of a transition waits
 * for the next one (whose action is `a'`), which reproduces the book's order exactly: `a'` is chosen from `Q` before
 * `Q(s, a)` changes. At termination the target is `r`; after a truncation (or when the next transition does not start
 * where the last one ended) it bootstraps from the epsilon-greedy expectation at `s'`.
 *
 * @param env - The environment.
 * @param options - Step size, discount, exploration, initial values and the observation coding.
 * @returns The agent.
 * @concept sarsa
 * @index agent SARSA.
 * @example
 * ```ts
 * import { sarsa } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = sarsa(cliffWalking.create(), { alpha: 0.5 })
 * const t = { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).previous // => { s: 36, a: 0, r: -1, s2: 24 }
 * ```
 */
export function sarsa<O>(
  env: TabularEnvLike<O>,
  options: TabularOptions<O> = {},
): ObservableAgent<SarsaState, O, number, TabularLearnChannels, TabularActChannels> {
  checkOptions('sarsa', options, {
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  return controlAgent<O, SarsaState, TabularLearnChannels>({
    name: 'sarsa',
    env,
    options,
    channels: tabularLearnChannels,
    report: (_, shared) => shared,
    extend: (b) => b,
    update: (s, t, _k, c) => {
      const w = workingTables(s)
      let delta = s.tdError
      const p = s.previous
      if (p !== undefined) {
        const boot = p.s2 === t.s ? (w.Q[t.s * c.nA + t.a] ?? 0) : policyValueAt(w.Q, p.s2, c)
        delta = towards(w, p.s * c.nA + p.a, p.r + c.gamma * boot, c.alpha)
      }
      if (!(t.terminated || t.truncated)) {
        return { ...s, Q: w.Q, visits: w.visits, tdError: delta, previous: { s: t.s, a: t.a, r: t.r, s2: t.s2 } }
      }
      const boot = t.terminated ? 0 : c.gamma * policyValueAt(w.Q, t.s2, c)
      delta = towards(w, t.s * c.nA + t.a, t.r + boot, c.alpha)
      const { previous: _p, ...rest } = s
      return { ...rest, Q: w.Q, visits: w.visits, tdError: delta }
    },
  })
}

/** Options of {@link expectedSarsa}. */
export interface ExpectedSarsaOptions<O> extends TabularOptions<O> {
  /** The epsilon of the target policy (default the behaviour's; 0 gives Q-learning). */
  readonly targetEpsilon?: number
}

/**
 * Expected SARSA (van Seijen et al. 2009; Sutton and Barto, section 6.6): TD control towards the expectation of the
 * next action value under the epsilon-greedy target policy, `r + gamma sum_a' pi(a' | s') Q(s', a')`, which removes
 * the variance of sampling `a'`. With `targetEpsilon` the target policy differs from the behaviour (off-policy).
 *
 * @param env - The environment.
 * @param options - Step size, discount, exploration, the target policy's epsilon and the observation coding.
 * @returns The agent.
 * @concept sarsa
 * @index agent Expected SARSA.
 * @example
 * ```ts
 * import { expectedSarsa } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = expectedSarsa(cliffWalking.create(), { alpha: 0.5, targetEpsilon: 0 })
 * const t = { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).Q[144] // => -0.5
 * ```
 */
export function expectedSarsa<O>(
  env: TabularEnvLike<O>,
  options: ExpectedSarsaOptions<O> = {},
): ObservableAgent<TabularState, O, number, TabularLearnChannels, TabularActChannels> {
  checkOptions('expectedSarsa', options, {
    targetEpsilon: 'number',
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  return controlAgent<O, TabularState, TabularLearnChannels>({
    name: 'expectedSarsa',
    env,
    options,
    channels: tabularLearnChannels,
    report: (_, shared) => shared,
    config: { targetEpsilon: options.targetEpsilon ?? 'behaviour' },
    extend: (b) => b,
    update: (s, t, _k, c) => {
      const eps = options.targetEpsilon ?? c.epsilon
      const target = t.r + (t.terminated ? 0 : c.gamma * policyValueAt(s.Q, t.s2, c, eps))
      const w = workingTables(s)
      const delta = towards(w, t.s * c.nA + t.a, target, c.alpha)
      return { ...s, Q: w.Q, visits: w.visits, tdError: delta }
    },
  })
}

// ------------------------------------------------------------------------------------------------ n-step SARSA

/** One remembered step of an episode. */
export interface TabularStep {
  readonly s: number
  readonly a: number
  readonly r: number
  readonly s2: number
}

/** Options of {@link nStepSarsa}. */
export interface NStepSarsaOptions<O> extends TabularOptions<O> {
  /** The number of steps (default 4). */
  readonly n?: number
  /** Bootstrap from the expected value at `S_{t+n}` (n-step expected SARSA) instead of `Q(S_{t+n}, A_{t+n})`. */
  readonly expected?: boolean
}

/** The state of {@link nStepSarsa}: the table and the last `n` steps waiting for their returns. */
export interface NStepSarsaState extends TabularState {
  readonly window: readonly TabularStep[]
}

/**
 * n-step SARSA (Sutton and Barto, section 7.2): the update of `Q(S_tau, A_tau)` waits until `n` more steps are known
 * and uses `G = R_{tau+1} + ... + gamma^{n-1} R_{tau+n} + gamma^n Q(S_{tau+n}, A_{tau+n})`; at termination the
 * remaining steps are updated with their truncated returns, and after a truncation they bootstrap from the
 * epsilon-greedy expectation at the last state. With `expected` the bootstrap is that expectation throughout
 * (n-step expected SARSA). `n = 1` is SARSA.
 *
 * @param env - The environment.
 * @param options - `n`, the expected variant, step size, discount, exploration and the observation coding.
 * @returns The agent.
 * @throws OmaiError with code `value` when `n` is not a positive integer.
 * @concept sarsa
 * @index agent n-step SARSA.
 * @example
 * ```ts
 * import { nStepSarsa } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = nStepSarsa(cliffWalking.create(), { n: 3 })
 * const t = { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).window // => [{ s: 36, a: 0, r: -1, s2: 24 }]
 * ```
 */
export function nStepSarsa<O>(
  env: TabularEnvLike<O>,
  options: NStepSarsaOptions<O> = {},
): ObservableAgent<NStepSarsaState, O, number, TabularLearnChannels, TabularActChannels> {
  checkOptions('nStepSarsa', options, {
    n: 'number',
    expected: 'boolean',
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const n = options.n ?? 4
  if (!(Number.isInteger(n) && n >= 1)) throw new OmaiError('value', 'nStepSarsa: n must be a positive integer')
  const expected = options.expected ?? false
  // Update window[0] with its rewards and `tail` (gamma^k times the bootstrap value, already discounted); the TD error.
  const updateFirst = (tables: WorkingTables, window: readonly TabularStep[], boot: number, c: Context): number => {
    const first = window[0] as TabularStep
    let g = 0
    let discount = 1
    for (const w of window) {
      g += discount * w.r
      discount *= c.gamma
    }
    return towards(tables, first.s * c.nA + first.a, g + discount * boot, c.alpha)
  }
  // Update every remembered step with the rewards after it; the last TD error (`delta` when there is none).
  const flush = (
    tables: WorkingTables,
    window: readonly TabularStep[],
    bootstrapAt: number | undefined,
    c: Context,
    delta: number,
  ): number => {
    let last = delta
    for (let i = 0; i < window.length; i++) {
      const boot = bootstrapAt === undefined ? 0 : policyValueAt(tables.Q, bootstrapAt, c)
      last = updateFirst(tables, window.slice(i), boot, c)
    }
    return last
  }
  return controlAgent<O, NStepSarsaState, TabularLearnChannels>({
    name: 'nStepSarsa',
    env,
    options,
    channels: tabularLearnChannels,
    report: (_, shared) => shared,
    config: { n, expected },
    extend: (b) => ({ ...b, window: [] }),
    update: (s, t, _k, c) => {
      const w = workingTables(s)
      let delta = s.tdError
      let window = s.window
      const last = window[window.length - 1]
      if (last !== undefined && last.s2 !== t.s) {
        // The experience does not continue the remembered steps: close them as if truncated.
        delta = flush(w, window, last.s2, c, delta)
        window = []
      }
      if (window.length === n) {
        const boot = expected ? policyValueAt(w.Q, t.s, c) : (w.Q[t.s * c.nA + t.a] ?? 0)
        delta = updateFirst(w, window, boot, c)
        window = window.slice(1)
      }
      window = [...window, { s: t.s, a: t.a, r: t.r, s2: t.s2 }]
      if (expected && window.length === n && !(t.terminated || t.truncated)) {
        delta = updateFirst(w, window, policyValueAt(w.Q, t.s2, c), c)
        window = window.slice(1)
      }
      if (t.terminated || t.truncated) {
        delta = flush(w, window, t.terminated ? undefined : t.s2, c, delta)
        window = []
      }
      return { ...s, Q: w.Q, visits: w.visits, tdError: delta, window }
    },
  })
}

// ------------------------------------------------------------------------------------------- Monte Carlo control

/** Options of {@link monteCarloControl}. */
export interface MonteCarloOptions<O> extends TabularOptions<O> {
  /** Update every visit of a pair in an episode instead of only the first (default false: first-visit). */
  readonly everyVisit?: boolean
  /**
   * Exploring starts (Sutton and Barto, section 5.3): the first action of every episode is uniformly random, and the
   * behaviour is greedy afterwards unless `epsilon` is given (it defaults to 0 with exploring starts).
   */
  readonly exploringStarts?: boolean
}

/** The state of {@link monteCarloControl}: the table and the steps of the current episode. */
export interface MonteCarloState extends TabularState {
  readonly episode: readonly TabularStep[]
}

/**
 * On-policy Monte Carlo control (Sutton and Barto, sections 5.3 and 5.4): the steps of an episode are buffered in the
 * state, and at its end every first visit (or every visit) of a state-action pair moves `Q` towards the return that
 * followed it, by sample averages (the default step size) or a constant step. The behaviour is epsilon-soft
 * (epsilon-greedy), or greedy with exploring starts. After a truncation the returns bootstrap from the epsilon-greedy
 * value of the last state.
 *
 * @param env - The environment (Blackjack's tuple observations are coded automatically).
 * @param options - First- or every-visit, exploring starts, step size, discount, exploration and the coding.
 * @returns The agent.
 * @concept monte-carlo-methods
 * @index agent On-policy Monte Carlo control.
 * @example
 * ```ts
 * import { monteCarloControl } from 'omai-engine/agents'
 * import { blackjack } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * monteCarloControl(blackjack.create(), { exploringStarts: true }).init(key(0)).nStates // => 704
 * ```
 */
export function monteCarloControl<O>(
  env: TabularEnvLike<O>,
  options: MonteCarloOptions<O> = {},
): ObservableAgent<MonteCarloState, O, number, TabularLearnChannels, TabularActChannels> {
  checkOptions('monteCarloControl', options, {
    everyVisit: 'boolean',
    exploringStarts: 'boolean',
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const everyVisit = options.everyVisit ?? false
  const es = options.exploringStarts ?? false
  return controlAgent<O, MonteCarloState, TabularLearnChannels>({
    name: 'monteCarloControl',
    env,
    options,
    channels: tabularLearnChannels,
    report: (_, shared) => shared,
    defaults: { alpha: 'sample-average', epsilon: es ? 0 : 0.1 },
    config: { everyVisit, exploringStarts: es },
    extend: (b) => ({ ...b, episode: [] }),
    startsAnywhere: (s) => es && s.episode.length === 0,
    update: (s, t, _k, c) => {
      const episode = [...s.episode, { s: t.s, a: t.a, r: t.r, s2: t.s2 }]
      if (!(t.terminated || t.truncated)) return { ...s, episode }
      const first = new Map<number, number>()
      for (const [j, e] of episode.entries()) {
        const i = e.s * c.nA + e.a
        if (!first.has(i)) first.set(i, j)
      }
      const Q = s.Q.slice()
      const visits = s.visits.slice()
      let g = t.terminated ? 0 : policyValueAt(s.Q, t.s2, c)
      let delta = 0
      for (let j = episode.length - 1; j >= 0; j--) {
        const e = episode[j] as TabularStep
        g = e.r + c.gamma * g
        const i = e.s * c.nA + e.a
        if (!everyVisit && first.get(i) !== j) continue
        const nv = (visits[i] ?? 0) + 1
        visits[i] = nv
        delta = g - (Q[i] ?? 0)
        Q[i] = (Q[i] ?? 0) + stepSizeAt(c.alpha, nv) * delta
      }
      return { ...s, Q, visits, tdError: delta, episode: [] }
    },
  })
}

// ------------------------------------------------------------------------------------------------ SARSA(lambda)

/** Eligibility traces: accumulating (`z += 1`), replacing (`z = 1`) or dutch (true online TD(lambda)). */
export type TraceKind = 'accumulating' | 'replacing' | 'dutch'

/** Options of {@link sarsaLambda}. */
export interface SarsaLambdaOptions<O> extends TabularOptions<O> {
  /** The trace decay (default 0.9). */
  readonly lambda?: number
  /** Accumulating (default) or replacing traces. */
  readonly trace?: 'accumulating' | 'replacing'
}

/** What a learning step of {@link sarsaLambda} can report. */
export interface SarsaLambdaLearnChannels extends TabularLearnChannels {
  readonly 'learn/traces': TensorSteps<'float64'>
}

/** The state of {@link sarsaLambda}: the table, the eligibility traces and the transition waiting for `a'`. */
export interface SarsaLambdaState extends SarsaState {
  readonly z: Float64Array
}

/**
 * SARSA(lambda) (Sutton and Barto, section 12.7): on-policy control with eligibility traces over state-action pairs.
 * Each step marks `z(s, a)` (accumulating or replacing), moves every entry by `alpha delta z` with
 * `delta = r + gamma Q(s', a') - Q(s, a)`, and decays the traces by `gamma lambda`; traces are cleared at the end of an
 * episode. As in {@link sarsa}, a transition's update waits for the next action.
 *
 * @param env - The environment.
 * @param options - `lambda`, trace kind, step size, discount, exploration and the observation coding.
 * @returns The agent.
 * @concept eligibility-traces
 * @index agent SARSA(lambda) with eligibility traces.
 * @example
 * ```ts
 * import { sarsaLambda } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * sarsaLambda(cliffWalking.create(), { lambda: 0.8, trace: 'replacing' }).init(key(0)).z.length // => 192
 * ```
 */
export function sarsaLambda<O>(
  env: TabularEnvLike<O>,
  options: SarsaLambdaOptions<O> = {},
): ObservableAgent<SarsaLambdaState, O, number, SarsaLambdaLearnChannels, TabularActChannels> {
  checkOptions('sarsaLambda', options, {
    lambda: 'number',
    trace: ['accumulating', 'replacing'],
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const lambda = options.lambda ?? 0.9
  const kind = options.trace ?? 'accumulating'
  const process = (
    Q: Float64Array,
    z: Float64Array,
    visits: Float64Array,
    i: number,
    target: number,
    c: Context,
  ): number => {
    const n = (visits[i] ?? 0) + 1
    visits[i] = n
    z[i] = kind === 'replacing' ? 1 : (z[i] ?? 0) + 1
    const delta = target - (Q[i] ?? 0)
    const step = stepSizeAt(c.alpha, n) * delta
    for (let j = 0; j < Q.length; j++) {
      const zj = z[j] ?? 0
      if (zj !== 0) {
        Q[j] = (Q[j] ?? 0) + step * zj
        z[j] = c.gamma * lambda * zj
      }
    }
    return delta
  }
  return controlAgent<O, SarsaLambdaState, SarsaLambdaLearnChannels>({
    name: 'sarsaLambda',
    env,
    options,
    config: { lambda, trace: kind },
    channels: {
      ...tabularLearnChannels,
      'learn/traces': stepChannels.float64(
        'the eligibility of every state-action pair carried to the next step (zero once an episode ends)',
        'states',
        'actions',
      ),
    },
    report: (s, shared) => ({ ...shared, 'learn/traces': () => tableTensor(s.z, s.nStates, s.nActions) }),
    extend: (b) => ({ ...b, z: new Float64Array(b.Q.length) }),
    update: (s, t, _k, c) => {
      const Q = s.Q.slice()
      let z = s.z.slice()
      const visits = s.visits.slice()
      let delta = s.tdError
      const p = s.previous
      if (p !== undefined) {
        const boot = p.s2 === t.s ? (Q[t.s * c.nA + t.a] ?? 0) : policyValueAt(Q, p.s2, c)
        delta = process(Q, z, visits, p.s * c.nA + p.a, p.r + c.gamma * boot, c)
        if (p.s2 !== t.s) z = new Float64Array(Q.length)
      }
      const { previous: _p, ...rest } = s
      if (!(t.terminated || t.truncated)) {
        return { ...rest, Q, z, visits, tdError: delta, previous: { s: t.s, a: t.a, r: t.r, s2: t.s2 } }
      }
      const boot = t.terminated ? 0 : c.gamma * policyValueAt(Q, t.s2, c)
      delta = process(Q, z, visits, t.s * c.nA + t.a, t.r + boot, c)
      return { ...rest, Q, z: new Float64Array(Q.length), visits, tdError: delta }
    },
  })
}

// ------------------------------------------------------------------------------------------ double Q-learning

/** The state of {@link doubleQLearning}: the two estimates and their average `Q` (which the agent acts on). */
export interface DoubleQState extends TabularState {
  readonly QA: Float64Array
  readonly QB: Float64Array
}

/** What a learning step of {@link doubleQLearning} can report. */
export interface DoubleQLearnChannels extends TabularLearnChannels {
  readonly 'learn/q-a': TensorSteps<'float64'>
  readonly 'learn/q-b': TensorSteps<'float64'>
}

/**
 * Double Q-learning (van Hasselt 2010; Sutton and Barto, section 6.7): two independent estimates; each step a fair
 * coin (`uniform(foldIn(key, 0)) < 0.5`) picks one to update, with the action chosen by that estimate and evaluated by
 * the other, `QA(s, a) <- r + gamma QB(s', argmax_a' QA(s', a'))`, which removes the maximisation bias of Q-learning.
 * The agent acts epsilon-greedily on the average `Q = (QA + QB) / 2`.
 *
 * @param env - The environment.
 * @param options - Step size, discount, exploration, initial values and the observation coding.
 * @returns The agent.
 * @concept q-learning
 * @index agent Double Q-learning.
 * @example
 * ```ts
 * import { doubleQLearning } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * doubleQLearning(cliffWalking.create()).init(key(0)).QA.length // => 192
 * ```
 */
export function doubleQLearning<O>(
  env: TabularEnvLike<O>,
  options: TabularOptions<O> = {},
): ObservableAgent<DoubleQState, O, number, DoubleQLearnChannels, TabularActChannels> {
  checkOptions('doubleQLearning', options, {
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  return controlAgent<O, DoubleQState, DoubleQLearnChannels>({
    name: 'doubleQLearning',
    env,
    options,
    channels: {
      ...tabularLearnChannels,
      'learn/q-a': stepChannels.float64('the first of the two estimates', 'states', 'actions'),
      'learn/q-b': stepChannels.float64('the second of the two estimates', 'states', 'actions'),
    },
    report: (s, shared) => ({
      ...shared,
      'learn/q-a': () => tableTensor(s.QA, s.nStates, s.nActions),
      'learn/q-b': () => tableTensor(s.QB, s.nStates, s.nActions),
    }),
    extend: (b) => ({ ...b, QA: b.Q.slice(), QB: b.Q.slice() }),
    update: (s, t, k, c) => {
      const useA = unit(foldIn(k, 0)) < 0.5
      const own = useA ? s.QA : s.QB
      const other = useA ? s.QB : s.QA
      const i = t.s * c.nA + t.a
      const target = t.r + (t.terminated ? 0 : c.gamma * (other[t.s2 * c.nA + argmaxAt(own, t.s2, c)] ?? 0))
      const w = workingTables({ Q: own, visits: s.visits })
      const delta = towards(w, i, target, c.alpha)
      const QA = useA ? w.Q : s.QA
      const QB = useA ? s.QB : w.Q
      return {
        ...s,
        QA,
        QB,
        Q: withEntry(s.Q, i, ((QA[i] ?? 0) + (QB[i] ?? 0)) / 2),
        visits: w.visits,
        tdError: delta,
      }
    },
  })
}

// --------------------------------------------------------------------------------------------------------- Dyna-Q

/** A deterministic learned model: the last reward and next state of every tried pair (`next = -1` when terminal). */
export interface TabularModel {
  readonly reward: Float64Array
  readonly next: Int32Array
  /** The step at which each pair was last tried (for Dyna-Q+). */
  readonly lastTried: Float64Array
  /** Pairs tried so far, in the order first tried. */
  readonly observed: readonly number[]
  /** States visited so far, in the order first visited. */
  readonly states: readonly number[]
}

const UNSEEN = -2

function emptyModel(size: number): TabularModel {
  return {
    reward: new Float64Array(size),
    next: new Int32Array(size).fill(UNSEEN),
    lastTried: new Float64Array(size),
    observed: [],
    states: [],
  }
}

function recordModel(m: TabularModel, t: Coded, nA: number, step: number): TabularModel {
  const i = t.s * nA + t.a
  const isNew = (m.next[i] ?? UNSEEN) === UNSEEN
  const next = m.next.slice()
  next[i] = t.terminated ? -1 : t.s2
  const lastTried = withEntry(m.lastTried, i, step)
  const newState = !m.states.includes(t.s)
  return {
    reward: withEntry(m.reward, i, t.r),
    next,
    lastTried,
    observed: isNew ? [...m.observed, i] : m.observed,
    states: newState ? [...m.states, t.s] : m.states,
  }
}

/** Options of {@link dynaQ}. */
export interface DynaQOptions<O> extends TabularOptions<O> {
  /** Planning updates per real step (default 10). */
  readonly planningSteps?: number
  /**
   * Dyna-Q+ (Sutton and Barto, section 8.3): planning rewards get the bonus `kappa sqrt(tau)` for pairs untried for
   * `tau` steps, and untried actions of visited states are planned as self-loops with reward 0 (default 0: Dyna-Q).
   */
  readonly kappa?: number
}

/** The state of {@link dynaQ}: the table and the learned model. */
export interface DynaQState extends TabularState {
  readonly model: TabularModel
}

/** What a learning step of {@link dynaQ} can report. */
export interface DynaQLearnChannels extends TabularLearnChannels {
  readonly 'learn/model-size': CountSteps
}

const modelSizeChannel = stepChannels.integer('state-action pairs in the learned model')

/**
 * Dyna-Q (Sutton and Barto, section 8.2): Q-learning from real experience, a deterministic model of the last outcome of
 * each tried pair, and `planningSteps` Q-learning updates per real step on pairs sampled uniformly from the model.
 * With `kappa > 0` it is Dyna-Q+, whose exploration bonus finds changed environments.
 *
 * @param env - The environment.
 * @param options - Planning steps, the Dyna-Q+ bonus, step size, discount, exploration and the observation coding.
 * @returns The agent.
 * @concept model-based-reinforcement-learning
 * @index agent Dyna-Q: Q-learning with a learned model.
 * @example
 * ```ts
 * import { dynaQ } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = dynaQ(cliffWalking.create(), { planningSteps: 5 })
 * const t = { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).model.observed // => [144]
 * ```
 */
export function dynaQ<O>(
  env: TabularEnvLike<O>,
  options: DynaQOptions<O> = {},
): ObservableAgent<DynaQState, O, number, DynaQLearnChannels, TabularActChannels> {
  checkOptions('dynaQ', options, {
    planningSteps: 'number',
    kappa: 'number',
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const planning = options.planningSteps ?? 10
  const kappa = options.kappa ?? 0
  return controlAgent<O, DynaQState, DynaQLearnChannels>({
    name: kappa > 0 ? 'dynaQPlus' : 'dynaQ',
    env,
    options,
    config: { planningSteps: planning, kappa },
    metrics: { modelSize: { description: 'state-action pairs in the learned model' } },
    channels: { ...tabularLearnChannels, 'learn/model-size': modelSizeChannel },
    report: (s, shared) => ({ ...shared, 'learn/model-size': () => s.model.observed.length }),
    extend: (b) => ({ ...b, model: emptyModel(b.Q.length) }),
    update: (s, t, k, c) => {
      const real = t.r + (t.terminated ? 0 : c.gamma * bestAt(s.Q, t.s2, c))
      // One copy of the tables for the real update and every planning update after it.
      const w = workingTables(s)
      const delta = towards(w, t.s * c.nA + t.a, real, c.alpha)
      const model = recordModel(s.model, t, c.nA, s.steps + 1)
      const u = uniform(foldIn(k, 1), [2 * planning]).data
      for (let p = 0; p < planning; p++) {
        let i: number
        if (kappa > 0) {
          const st = model.states[Math.min(model.states.length - 1, Math.floor((u[2 * p] ?? 0) * model.states.length))]
          const here = c.legal?.(st ?? 0)
          const pick = Math.floor((u[2 * p + 1] ?? 0) * (here === undefined ? c.nA : here.length))
          const action = here === undefined ? Math.min(c.nA - 1, pick) : (here[Math.min(here.length - 1, pick)] ?? 0)
          i = (st ?? 0) * c.nA + action
        } else
          i =
            model.observed[Math.min(model.observed.length - 1, Math.floor((u[2 * p] ?? 0) * model.observed.length))] ??
            0
        const nextState = model.next[i] ?? UNSEEN
        const sa = Math.floor(i / c.nA)
        // Untried actions (Dyna-Q+ only) lead back to their state with reward 0.
        const reward = nextState === UNSEEN ? 0 : (model.reward[i] ?? 0)
        const bonus = kappa > 0 ? kappa * Math.sqrt(s.steps + 1 - (model.lastTried[i] ?? 0)) : 0
        const to = nextState === UNSEEN ? sa : nextState
        const target = reward + bonus + (to < 0 ? 0 : c.gamma * bestAt(w.Q, to, c))
        towards(w, i, target, c.alpha, false)
      }
      return { ...s, Q: w.Q, visits: w.visits, tdError: delta, model }
    },
    stats: (s) => ({ modelSize: s.model.observed.length }),
  })
}

// ------------------------------------------------------------------------------------------- prioritised sweeping

/** Options of {@link prioritizedSweeping}. */
export interface PrioritizedSweepingOptions<O> extends TabularOptions<O> {
  /** Updates from the priority queue per real step (default 10). */
  readonly planningSteps?: number
  /** Pairs enter the queue only when their priority exceeds this (default 1e-4). */
  readonly theta?: number
}

/** An entry of the priority queue: a state-action pair and its priority `|target - Q|`. */
export interface SweepEntry {
  readonly priority: number
  readonly pair: number
}

/** What a learning step of {@link prioritizedSweeping} can report. */
export interface PrioritizedSweepingLearnChannels extends TabularLearnChannels {
  readonly 'learn/model-size': CountSteps
  readonly 'learn/queue-size': CountSteps
}

/** The pairs waiting in the queue: those with a current priority. */
const queueSize = (s: { readonly queued: Float64Array }): number => {
  let n = 0
  for (const x of s.queued) if (x > 0) n += 1
  return n
}

/** The state of {@link prioritizedSweeping}: the table, the model, predecessors and the priority queue. */
export interface PrioritizedSweepingState extends TabularState {
  readonly model: TabularModel
  /** For every state, the pairs the model predicts lead to it. */
  readonly predecessors: readonly (readonly number[])[]
  /** The queue's entries in heap order; entries whose priority differs from `queued` are stale. */
  readonly queue: readonly SweepEntry[]
  /** The current priority of every queued pair (0 when not queued). */
  readonly queued: Float64Array
}

// Highest priority first; equal priorities by the lower pair index, so the order is a total order.
const sweepOrder = (x: SweepEntry, y: SweepEntry): number => y.priority - x.priority || x.pair - y.pair

/**
 * Prioritised sweeping (Moore and Atkeson 1993; Sutton and Barto, section 8.4): a deterministic model plus a priority
 * queue (the binary heap of `lib/base`) of pairs whose values would change by more than `theta`. Each real step
 * queues its pair by `|r + gamma max Q(s') - Q(s, a)|`, then up to `planningSteps` of the most urgent pairs are updated
 * from the model, and the predecessors of each updated state are queued by their own priorities, so value changes
 * propagate backwards from where they happen.
 *
 * @param env - The environment.
 * @param options - Planning steps, the threshold, step size, discount, exploration and the observation coding.
 * @returns The agent.
 * @concept model-based-reinforcement-learning
 * @index agent Prioritised sweeping.
 * @example
 * ```ts
 * import { prioritizedSweeping } from 'omai-engine/agents'
 * import { cliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = prioritizedSweeping(cliffWalking.create(), { alpha: 1, gamma: 1 })
 * const t = { observation: 36, action: 0, reward: -1, nextObservation: 24, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).Q[144] // => -1
 * ```
 */
export function prioritizedSweeping<O>(
  env: TabularEnvLike<O>,
  options: PrioritizedSweepingOptions<O> = {},
): ObservableAgent<PrioritizedSweepingState, O, number, PrioritizedSweepingLearnChannels, TabularActChannels> {
  checkOptions('prioritizedSweeping', options, {
    planningSteps: 'number',
    theta: 'number',
    alpha: 'any',
    gamma: 'number',
    epsilon: 'any',
    epsilonUnit: ['steps', 'episodes'],
    initialValue: 'number',
    legalActions: 'any',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const planning = options.planningSteps ?? 10
  const theta = options.theta ?? 1e-4
  return controlAgent<O, PrioritizedSweepingState, PrioritizedSweepingLearnChannels>({
    name: 'prioritizedSweeping',
    env,
    options,
    config: { planningSteps: planning, theta },
    metrics: { queueSize: { description: 'pairs waiting in the priority queue' } },
    channels: {
      ...tabularLearnChannels,
      'learn/model-size': modelSizeChannel,
      'learn/queue-size': stepChannels.integer('pairs waiting in the priority queue'),
    },
    report: (s, shared) => ({
      ...shared,
      'learn/model-size': () => s.model.observed.length,
      'learn/queue-size': () => queueSize(s),
    }),
    extend: (b) => ({
      ...b,
      model: emptyModel(b.Q.length),
      predecessors: Array.from({ length: b.nStates }, () => []),
      queue: [],
      queued: new Float64Array(b.Q.length),
    }),
    update: (s, t, _k, c) => {
      const model = recordModel(s.model, t, c.nA, s.steps + 1)
      const i0 = t.s * c.nA + t.a
      let predecessors = s.predecessors
      if (!t.terminated && !(predecessors[t.s2] ?? []).includes(i0)) {
        const copy = predecessors.slice()
        copy[t.s2] = [...(s.predecessors[t.s2] ?? []), i0]
        predecessors = copy
      }
      const Q = s.Q.slice()
      const visits = withEntry(s.visits, i0, (s.visits[i0] ?? 0) + 1)
      const queued = s.queued.slice()
      // The stored queue is a heap's own order: it is copied, not sifted again.
      const q = heap(sweepOrder, s.queue, { ordered: true })
      const targetOf = (i: number): number => {
        const nx = model.next[i] ?? -1
        return (model.reward[i] ?? 0) + (nx < 0 ? 0 : c.gamma * bestAt(Q, nx, c))
      }
      const push = (i: number): void => {
        const p = Math.abs(targetOf(i) - (Q[i] ?? 0))
        if (p > theta && p > (queued[i] ?? 0)) {
          queued[i] = p
          q.push({ priority: p, pair: i })
        }
      }
      const delta = targetOf(i0) - (Q[i0] ?? 0)
      push(i0)
      let done = 0
      while (done < planning && q.size > 0) {
        const e = q.pop() as SweepEntry
        if (e.priority !== queued[e.pair]) continue
        queued[e.pair] = 0
        done += 1
        Q[e.pair] =
          (Q[e.pair] ?? 0) +
          stepSizeAt(c.alpha, Math.max(visits[e.pair] ?? 0, 1)) * (targetOf(e.pair) - (Q[e.pair] ?? 0))
        for (const j of predecessors[Math.floor(e.pair / c.nA)] ?? []) push(j)
      }
      return { ...s, Q, visits, tdError: delta, model, predecessors, queue: q.toArray(), queued }
    },
    stats: (s) => ({ queueSize: queueSize(s) }),
  })
}

// ------------------------------------------------------------------------------------------ TD prediction

/** A policy to evaluate: a function of observations, or action probabilities per state index. */
export type EvaluatedPolicy<O> = Policy<O, number> | readonly (readonly number[])[]

/** Options of {@link td0} and {@link tdLambda}. */
export interface TdOptions<O> extends TabularCodingOptions<O> {
  /** The policy to evaluate and follow (default uniformly random actions). */
  readonly policy?: EvaluatedPolicy<O>
  /** Step size (default 0.1; `'sample-average'` uses `1 / n(s)`). */
  readonly alpha?: StepSize
  /** Discount (default 0.99). */
  readonly gamma?: number
  /** Initial state values (default 0). */
  readonly initialValue?: number
}

/** The state of a TD prediction agent: state values, visit counts and, for TD(lambda), the traces. */
export interface TdState {
  readonly nStates: number
  readonly nActions: number
  readonly V: Float64Array
  readonly visits: Float64Array
  readonly steps: number
  readonly episodes: number
  readonly tdError: number
  /** Eligibility traces (TD(lambda) only). */
  readonly z?: Float64Array
  /** The previous next-state value of true online TD(lambda). */
  readonly vOld?: number
  /**
   * The traces that weighted the latest update (TD(lambda) only). `z` is cleared when an episode ends, so on the
   * last step of an episode this still holds the traces that weighted its TD error.
   */
  readonly lastTraces?: Float64Array
  /** The steps whose n-step returns are not complete yet ({@link nStepTd} only), oldest first. */
  readonly window?: readonly TdStep[]
}

/** A step remembered by {@link nStepTd} until its n-step return is complete. */
export interface TdStep {
  readonly s: number
  readonly r: number
  /** The state reached (the one whose value the return bootstraps from when the step is the last of the window). */
  readonly s2: number
  /** The step size the update of `s` uses, fixed when `s` was visited. */
  readonly alpha: number
}

/** What a learning step of a tabular prediction agent can report. */
export interface TdLearnChannels {
  readonly 'learn/values': TensorSteps<'float64'>
  readonly 'learn/visits': TensorSteps<'int32'>
  readonly 'learn/td-error': RealSteps
}

const tdLearnChannels: ChannelTable<TdLearnChannels> = {
  'learn/values': stepChannels.float64('the value of every state', 'states'),
  'learn/visits': stepChannels.int32('the visits of every state so far', 'states'),
  'learn/td-error': stepChannels.real('TD error of the last update (of an earlier step while one waits)'),
}

/** What lies behind an action of a tabular prediction agent; the action itself follows the given policy. */
export interface TdActChannels {
  readonly 'act/state': CountSteps
  readonly 'act/value': RealSteps
}

const tdActChannels: ChannelTable<TdActChannels> = {
  'act/state': stepChannels.integer('the row of the table the observation is coded to'),
  'act/value': stepChannels.real('the value learnt so far for that state'),
}

function predictionAgent<O, L extends PerStep<L>>(
  name: string,
  env: TabularEnvLike<O>,
  options: TdOptions<O>,
  config: Readonly<Record<string, Json>>,
  channels: ChannelTable<L>,
  report: (state: TdState, shared: LearnReport<TdLearnChannels>) => LearnReport<L>,
  update: (s: TdState, t: Coded, alpha: number, gamma: number) => TdState,
): ObservableAgent<TdState, O, number, L, TdActChannels> {
  const coding = tabularCoding(env, options, name)
  const { nStates: nS, nActions: nA } = coding
  checkRanges('predictionAgent', options, { gamma: 'discount' })
  const gamma = options.gamma ?? 0.99
  const alpha = options.alpha ?? 0.1
  const policy = options.policy
  const pick = (obs: O, k: Key): number => {
    if (policy === undefined) return randomIndex(k, nA)
    if (typeof policy === 'function') return policy(obs, k)
    const probs = policy[coding.encode(obs)] ?? []
    const u = unit(k)
    let acc = 0
    for (const [a, p] of probs.entries()) {
      acc += p
      if (u < acc) return a
    }
    return probs.length - 1
  }
  return observableAgent<TdState, O, number, L, TdActChannels>({
    name,
    config: {
      nStates: nS,
      nActions: nA,
      gamma,
      alpha: stepSizeConfig(alpha),
      policy: policy === undefined ? 'uniform' : typeof policy === 'function' ? 'function' : 'table',
      ...config,
    },
    metrics: { tdError: { description: 'TD error of the last update' } },
    init: () => ({
      nStates: nS,
      nActions: nA,
      V: filled(nS, options.initialValue ?? 0),
      visits: new Float64Array(nS),
      steps: 0,
      episodes: 0,
      tdError: 0,
    }),
    channels: { learn: channels, act: tdActChannels },
    decide: (s, obs, k, step) => {
      const state = step('state', () => coding.encode(obs))
      return {
        action: step('action', () => pick(obs, k)),
        channels: { 'act/state': state, 'act/value': step('act/value', () => s.V[state()] ?? 0) },
      }
    },
    report: (s) =>
      report(s, {
        'learn/values': () => tableTensor(s.V, nS),
        'learn/visits': () => countTensor(s.visits, nS),
        'learn/td-error': () => s.tdError,
      }),
    greedy: (_, obs) =>
      policy !== undefined && typeof policy !== 'function'
        ? argmaxOf(policy[coding.encode(obs)] ?? [0])
        : pick(obs, GREEDY_KEY),
    learn: (s, t, _k) => {
      const coded: Coded = {
        s: coding.encode(t.observation),
        a: t.action,
        r: t.reward,
        s2: coding.encode(t.nextObservation),
        terminated: t.terminated,
        truncated: t.truncated,
      }
      const n = (s.visits[coded.s] ?? 0) + 1
      const next = update({ ...s, visits: withEntry(s.visits, coded.s, n) }, coded, stepSizeAt(alpha, n), gamma)
      return { ...next, steps: s.steps + 1, episodes: s.episodes + (t.terminated || t.truncated ? 1 : 0) }
    },
    stats: (s) => ({ tdError: s.tdError }),
  })
}

/**
 * TD(0) prediction (Sutton 1988; Sutton and Barto, section 6.1): learns the state values of a given policy, which it
 * also follows, by `V(s) <- V(s) + alpha (r + gamma V(s') - V(s))` (no bootstrap after termination).
 *
 * @param env - The environment.
 * @param options - The policy (a function or a probability table; default uniform), step size, discount, initial
 *   values and the observation coding.
 * @returns The agent; its values are `state.V`.
 * @concept temporal-difference-learning
 * @index agent TD(0) prediction.
 * @example
 * ```ts
 * import { td0 } from 'omai-engine/agents'
 * import { riverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = td0(riverSwim.create(), { alpha: 0.5, gamma: 0.9 })
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).V[0] // => 0.5
 * ```
 */
export function td0<O>(
  env: TabularEnvLike<O>,
  options: TdOptions<O> = {},
): ObservableAgent<TdState, O, number, TdLearnChannels, TdActChannels> {
  checkOptions('td0', options, {
    policy: 'any',
    alpha: 'any',
    gamma: 'number',
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const update = (s: TdState, t: Coded, alpha: number, gamma: number): TdState => {
    const delta = t.r + (t.terminated ? 0 : gamma * (s.V[t.s2] ?? 0)) - (s.V[t.s] ?? 0)
    return { ...s, V: withEntry(s.V, t.s, (s.V[t.s] ?? 0) + alpha * delta), tdError: delta }
  }
  return predictionAgent('td0', env, options, {}, tdLearnChannels, (_, shared) => shared, update)
}

/** Options of {@link tdLambda}. */
export interface TdLambdaOptions<O> extends TdOptions<O> {
  /** The trace decay (default 0.9). */
  readonly lambda?: number
  /** Accumulating (default), replacing, or dutch traces (true online TD(lambda)). */
  readonly trace?: TraceKind
}

/** What a learning step of {@link tdLambda} can report. */
export interface TdLambdaLearnChannels extends TdLearnChannels {
  readonly 'learn/traces': TensorSteps<'float64'>
}

/**
 * TD(lambda) prediction with eligibility traces (Sutton and Barto, sections 12.2 and 12.5): traces decay by
 * `gamma lambda` and mark the visited state (accumulating `z(s) += 1` or replacing `z(s) = 1`), and every value moves
 * by `alpha delta z`. Dutch traces give true online TD(lambda) (van Seijen and Sutton 2014), which matches the online
 * lambda-return algorithm exactly. Traces reset at the end of each episode; lambda = 0 is TD(0), lambda = 1 with
 * accumulating traces is every-visit Monte Carlo for episodic tasks.
 *
 * @param env - The environment.
 * @param options - `lambda`, trace kind, the policy, step size, discount and the observation coding.
 * @returns The agent; its values are `state.V`.
 * @concept eligibility-traces
 * @index agent TD(lambda) prediction.
 * @example
 * ```ts
 * import { tdLambda } from 'omai-engine/agents'
 * import { riverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = tdLambda(riverSwim.create(), { alpha: 0.5, lambda: 0.5, trace: 'dutch' })
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 0, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).V[0] // => 0.5
 * ```
 */
export function tdLambda<O>(
  env: TabularEnvLike<O>,
  options: TdLambdaOptions<O> = {},
): ObservableAgent<TdState, O, number, TdLambdaLearnChannels, TdActChannels> {
  checkOptions('tdLambda', options, {
    lambda: 'number',
    trace: ['accumulating', 'replacing', 'dutch'],
    policy: 'any',
    alpha: 'any',
    gamma: 'number',
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const lambda = options.lambda ?? 0.9
  const kind = options.trace ?? 'accumulating'
  const channels: ChannelTable<TdLambdaLearnChannels> = {
    ...tdLearnChannels,
    'learn/traces': stepChannels.float64('the eligibility that weighted the last update, per state', 'states'),
  }
  const report = (s: TdState, shared: LearnReport<TdLearnChannels>): LearnReport<TdLambdaLearnChannels> => ({
    ...shared,
    'learn/traces': () => tableTensor(s.lastTraces ?? new Float64Array(s.nStates), s.nStates),
  })
  const update = (s: TdState, t: Coded, alpha: number, gamma: number): TdState => {
    const V = s.V.slice()
    const z = s.z === undefined ? new Float64Array(V.length) : s.z.slice()
    const v = V[t.s] ?? 0
    const v2 = t.terminated ? 0 : (V[t.s2] ?? 0)
    const delta = t.r + gamma * v2 - v
    const decay = gamma * lambda
    if (kind === 'dutch') {
      // True online TD(lambda) with one-hot features: z <- gamma lambda z + (1 - alpha gamma lambda z_s) e_s and
      // V <- V + alpha (delta + v - vOld) z - alpha (v - vOld) e_s.
      const zs = z[t.s] ?? 0
      for (let j = 0; j < z.length; j++) z[j] = decay * (z[j] ?? 0)
      z[t.s] = (z[t.s] ?? 0) + 1 - alpha * decay * zs
      const vOld = s.vOld ?? 0
      for (let j = 0; j < V.length; j++) V[j] = (V[j] ?? 0) + alpha * (delta + v - vOld) * (z[j] ?? 0)
      V[t.s] = (V[t.s] ?? 0) - alpha * (v - vOld)
    } else {
      for (let j = 0; j < z.length; j++) z[j] = decay * (z[j] ?? 0)
      z[t.s] = kind === 'replacing' ? 1 : (z[t.s] ?? 0) + 1
      for (let j = 0; j < V.length; j++) V[j] = (V[j] ?? 0) + alpha * delta * (z[j] ?? 0)
    }
    const ended = t.terminated || t.truncated
    return { ...s, V, z: ended ? new Float64Array(V.length) : z, lastTraces: z, vOld: ended ? 0 : v2, tdError: delta }
  }
  return predictionAgent('tdLambda', env, options, { lambda, trace: kind }, channels, report, update)
}

/** Options of {@link nStepTd}. */
export interface NStepTdOptions<O> extends TdOptions<O> {
  /** Steps of reward before the bootstrap: a positive integer, or `Infinity` for every-visit Monte Carlo. */
  readonly n: number
}

/**
 * n-step TD prediction (Sutton and Barto, section 7.1): keeps the last n states and rewards and, at time t + n, moves
 * `V(S_t)` towards the n-step return `G = R_{t+1} + gamma R_{t+2} + ... + gamma^{n-1} R_{t+n} + gamma^n V(S_{t+n})`.
 * At the end of an episode the steps still waiting are updated with their truncated returns: a termination
 * bootstraps from nothing, a truncation (a time limit) from `V` of the state reached. `n = 1` is {@link td0}, and
 * `n = Infinity` is sequential every-visit Monte Carlo prediction with a constant (or scheduled) step size, applied
 * as each episode ends. The step of `V(S_t)` is the one fixed when the state was visited.
 *
 * @param env - The environment.
 * @param options - `n`, the policy to evaluate and follow, step size, discount, initial values and the observation
 *   coding.
 * @returns The agent; its values are `state.V` and the steps still waiting are `state.window`.
 * @throws OmaiError with code `value` when `n` is neither a positive integer nor `Infinity`.
 * @concept temporal-difference-learning
 * @index agent n-step TD prediction.
 * @example
 * ```ts
 * import { nStepTd } from 'omai-engine/agents'
 * import { riverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = nStepTd(riverSwim.create(), { n: 2, alpha: 0.5, gamma: 0.5 })
 * const t = { observation: 0, action: 0, reward: 1, nextObservation: 1, terminated: false, truncated: false }
 * agent.learn(agent.init(key(0)), t, key(1)).window?.length // => 1
 * ```
 */
export function nStepTd<O>(
  env: TabularEnvLike<O>,
  options: NStepTdOptions<O>,
): ObservableAgent<TdState, O, number, TdLearnChannels, TdActChannels> {
  checkOptions('nStepTd', options, {
    n: 'number',
    policy: 'any',
    alpha: 'any',
    gamma: 'number',
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const n = options.n
  if (!((Number.isInteger(n) && n >= 1) || n === Number.POSITIVE_INFINITY))
    throw new OmaiError('value', 'nStepTd: n must be a positive integer or Infinity')
  const update = (s: TdState, t: Coded, alpha: number, gamma: number): TdState => {
    const V = s.V.slice()
    // Move the value of the oldest step of `steps` towards its return, bootstrapping from `boot` after the last one.
    const update = (steps: readonly TdStep[], boot: number): number => {
      let g = 0
      let discount = 1
      for (const w of steps) {
        g += discount * w.r
        discount *= gamma
      }
      const first = steps[0] as TdStep
      const delta = g + discount * boot - (V[first.s] ?? 0)
      V[first.s] = (V[first.s] ?? 0) + first.alpha * delta
      return delta
    }
    let delta = s.tdError
    let window = s.window ?? []
    const previous = window[window.length - 1]
    if (previous !== undefined && previous.s2 !== t.s) {
      // The experience does not continue the remembered steps: close them as if truncated.
      for (let i = 0; i < window.length; i++) delta = update(window.slice(i), V[previous.s2] ?? 0)
      window = []
    }
    window = [...window, { s: t.s, r: t.r, s2: t.s2, alpha }]
    const boot = t.terminated ? 0 : (V[t.s2] ?? 0)
    if (window.length === n) {
      delta = update(window, boot)
      window = window.slice(1)
    }
    if (t.terminated || t.truncated) {
      for (let i = 0; i < window.length; i++) delta = update(window.slice(i), boot)
      window = []
    }
    return { ...s, V, tdError: delta, window }
  }
  const config = { n: Number.isFinite(n) ? n : 'Infinity' }
  return predictionAgent('nStepTd', env, options, config, tdLearnChannels, (_, shared) => shared, update)
}

// ------------------------------------------------------------------------------------------------- inspection
