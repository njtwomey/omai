/**
 * A two-level agent over subgoals on a tabular task: the top level chooses a subgoal state and learns its values by
 * SMDP Q-learning (the value of a subgoal in a state moves towards the discounted reward collected while pursuing it
 * plus the discounted best value where the pursuit ended), and the bottom level drives to the subgoal, either with
 * policies solved in advance from a model of the environment or with a goal-conditioned Q-table that it learns at the
 * same time from the intrinsic reward -1 per step, updating the table for every subgoal at once from each move
 * (hindsight relabelling in its tabular form). A pursuit ends on arrival, after a fixed number of steps, or with the
 * episode.
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  type Env,
  type EnvModel,
  epsilonGreedyProbabilities,
  type NoAgentChannels,
  type ObservableAgent,
  observableAgent,
} from '../rl/index.ts'
import { fromVector, oneHot, toFlat } from '../tensor/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type CountSteps,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  type WrittenChoices,
} from '../trace/index.ts'
import {
  argmaxRandom,
  epsilonGreedyRow,
  explores,
  filled,
  nested,
  type Rate,
  randomIndex,
  rateAt,
  row,
  type StepSize,
  stepSizeAt,
  type TabularCodingOptions,
  type TabularEnvLike,
  tableTensor,
  tabularCoding,
} from './_tabular.ts'
import { subgoalOption } from './hierarchical.ts'

/** Options of {@link twoLevelAgent}. */
export interface TwoLevelAgentOptions<O> extends TabularCodingOptions<O> {
  /** The subgoals the top level chooses among, as state indices. */
  readonly subgoals: readonly number[]
  /** The most primitive steps of one pursuit of a subgoal. */
  readonly horizon: number
  /**
   * The bottom level: `'model'` follows a policy per subgoal solved from `model` in advance (the one of
   * {@link subgoalOption}), `'learnt'` learns a goal-conditioned Q-table from -1 per step.
   */
  readonly low: 'model' | 'learnt'
  /** The environment model `'model'` solves the skills on (default the environment's own). */
  readonly model?: EnvModel<number, number>
  /** The discount per primitive step of the top level (default 0.99). */
  readonly gamma?: number
  /** The step size of the top level (default 0.5). */
  readonly alpha?: StepSize
  /** The exploration rate of the top level, and of the bottom level unless `lowEpsilon` (default 0.1). */
  readonly epsilon?: Rate
  /** The step size of the learnt bottom level (default 0.5). */
  readonly lowAlpha?: number
  /** The discount of the bottom level, which prices reaching a subgoal by distance (default 0.95). */
  readonly lowGamma?: number
  /** The exploration rate of the learnt bottom level (default `epsilon`). */
  readonly lowEpsilon?: Rate
  /** Whether each move updates the bottom table for every subgoal (`'all-goals'`, default) or only for the pursued one. */
  readonly relabel?: 'all-goals' | 'none'
  /** The starting value of the top level (default 0). */
  readonly initialValue?: number
}

/** The subgoal being pursued: which one, where the pursuit began and what it has collected. */
export interface RunningSubgoal {
  /** Index into the subgoals. */
  readonly goal: number
  readonly start: number
  readonly reward: number
  /** `gamma^k` after `k` steps. */
  readonly discount: number
  readonly length: number
}

/** The state of {@link twoLevelAgent}. */
export interface TwoLevelState {
  readonly nStates: number
  readonly nSubgoals: number
  readonly nActions: number
  /** Top-level values `[state * nSubgoals + subgoal]`. */
  readonly high: Float64Array
  readonly highVisits: Float64Array
  /** Bottom-level values per state, `low[s][subgoal * nActions + action]` (empty for `'model'`). Rows are replaced, never changed. */
  readonly low: readonly Float64Array[]
  readonly steps: number
  readonly episodes: number
  /** Subgoal choices made so far. */
  readonly decisions: number
  readonly key: Key
  readonly running?: RunningSubgoal
  readonly tdError: number
  /** Steps of the last pursuit that ended. */
  readonly lastLength: number
}

/** A greedy walk of a trained two-level agent. */
export interface TwoLevelRollout {
  /** The states visited, the start first. */
  readonly path: number[]
  /** The subgoal states chosen, in order. */
  readonly chosen: number[]
}

/** What a learning step of {@link twoLevelAgent} can report. */
export interface TwoLevelLearnChannels {
  readonly 'learn/subgoal-values': TensorSteps<'float64'>
  readonly 'learn/low-values': TensorSteps<'float64'>
  readonly 'learn/td-error': RealSteps
  readonly 'learn/pursuit-length': CountSteps
  readonly 'learn/epsilon': RealSteps
}

const learnChannels: ChannelTable<TwoLevelLearnChannels> = {
  'learn/subgoal-values': stepChannels.float64('the value of every subgoal in every state', 'states', 'subgoals'),
  'learn/low-values': stepChannels.float64(
    "the bottom level's action values for every subgoal, in the state the step started in (zeros with low 'model')",
    'subgoals',
    'actions',
  ),
  'learn/td-error': stepChannels.real('TD error of the last subgoal update'),
  'learn/pursuit-length': stepChannels.integer('steps of the last pursuit to end'),
  'learn/epsilon': stepChannels.real('exploration rate of the top level'),
}

/** What lies behind a primitive action of {@link twoLevelAgent}. */
export interface TwoLevelActChannels {
  readonly 'act/subgoal': CountSteps
  readonly 'act/new-subgoal': CountSteps
  readonly 'act/explored-subgoal': CountSteps
  readonly 'act/subgoal-values': TensorSteps<'float64'>
  readonly 'act/values': TensorSteps<'float64'>
  readonly 'act/probabilities': TensorSteps<'float64'>
  readonly 'act/explored': CountSteps
}

const actChannels: ChannelTable<TwoLevelActChannels> = {
  'act/subgoal': stepChannels.integer('the state the pursued subgoal is'),
  'act/new-subgoal': stepChannels.integer('1 when the subgoal was chosen at this step, 0 while it is pursued'),
  'act/explored-subgoal': stepChannels.integer('1 for a subgoal drawn at random at this step, else 0'),
  'act/subgoal-values': stepChannels.float64('the value of each subgoal in the state', 'subgoals'),
  'act/values': stepChannels.float64("the bottom level's value of each action (zeros with low 'model')", 'actions'),
  'act/probabilities': stepChannels.float64('the probability of each action under the bottom level', 'actions'),
  'act/explored': stepChannels.integer('1 for an action drawn at random, else 0'),
}

/**
 * The agent of {@link twoLevelAgent}: an observable agent that can also walk its greedy policy through an environment,
 * with whichever channels are switched on.
 */
export interface TwoLevelAgent<O, LC = NoAgentChannels, QC = NoAgentChannels>
  extends ObservableAgent<TwoLevelState, O, number, TwoLevelLearnChannels, TwoLevelActChannels, LC, QC> {
  /** The same agent with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<TwoLevelLearnChannels> = NoAgentChannels,
    const W extends ChannelChoices<TwoLevelActChannels> = NoAgentChannels,
  >(choices: {
    readonly learn?: WrittenChoices<U, TwoLevelLearnChannels>
    readonly act?: WrittenChoices<W, TwoLevelActChannels>
  }): TwoLevelAgent<O, U, W>
  /**
   * Walk the greedy policy: from the state `start` (a tabular environment's state is its index; default a reset), choose
   * the best subgoal, drive to it for at most `horizon` steps, and repeat until the episode ends or `maxSteps` passes.
   */
  rollout(
    state: TwoLevelState,
    env: Env<number, O, number>,
    options?: { readonly start?: number; readonly maxSteps?: number; readonly key?: Key },
  ): TwoLevelRollout
}

/**
 * A two-level agent over subgoal states (see the module's description): SMDP Q-learning over the subgoals above, either
 * pre-solved subgoal policies or a goal-conditioned Q-table learnt with all-goals updates below. It acts in primitive
 * actions like the other option agents; its state tracks the pursuit in progress, and new subgoals come from its own
 * key stream so `act` and `learn` agree on them. Evaluated (`greedy`), it keeps pursuing the current subgoal and
 * otherwise takes the best one.
 *
 * @param env - The environment (discrete observations, or give `encode`); `'model'` also needs its model.
 * @param options - The subgoals, the pursuit horizon, the kind of bottom level and the learning rates.
 * @returns The agent, with a `rollout` of its greedy policy.
 * @throws OmaiError with code `value` for no subgoals, a subgoal outside the states, a horizon below 1, or `'model'` without a model.
 * @concept options-framework
 * @index agent Two-level subgoal agent: SMDP Q-learning above, model skills or a learnt table below.
 * @example
 * ```ts
 * import { twoLevelAgent } from 'omai-engine/agents'
 * import { makeCliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = makeCliffWalking()
 * const agent = twoLevelAgent(env, { subgoals: [3, 11, 47], horizon: 8, low: 'learnt' })
 * agent.init(key(0)).high.length // => 144
 * ```
 */
export function twoLevelAgent<O>(env: TabularEnvLike<O>, options: TwoLevelAgentOptions<O>): TwoLevelAgent<O> {
  checkOptions('twoLevelAgent', options, {
    subgoals: 'any',
    horizon: 'number',
    low: ['model', 'learnt'],
    model: 'any',
    gamma: 'number',
    alpha: 'any',
    epsilon: 'any',
    lowAlpha: 'number',
    lowGamma: 'number',
    lowEpsilon: 'any',
    relabel: ['none', 'all-goals'],
    initialValue: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const coding = tabularCoding(env, options, 'twoLevelAgent')
  const { nStates: nS, nActions: nA } = coding
  const goals = options.subgoals
  const nG = goals.length
  if (nG === 0) throw new OmaiError('value', 'twoLevelAgent: give at least one subgoal')
  if (goals.some((g) => !(Number.isInteger(g) && g >= 0 && g < nS)))
    throw new OmaiError('value', `twoLevelAgent: every subgoal must be a state in 0 ... ${nS - 1}`)
  const horizon = options.horizon
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `twoLevelAgent: horizon must be a positive integer, got ${horizon}`)
  const gamma = options.gamma ?? 0.99
  const alpha = options.alpha ?? 0.5
  const epsilon = options.epsilon ?? 0.1
  const lowAlpha = options.lowAlpha ?? 0.5
  const lowGamma = options.lowGamma ?? 0.95
  const lowEpsilon = options.lowEpsilon ?? epsilon
  const relabel = options.relabel ?? 'all-goals'
  const learnt = options.low === 'learnt'
  // The pre-solved skills: the best move in every state for every subgoal.
  const skills: number[][] = []
  if (!learnt) {
    // A wrapped environment (a time limit) keeps no model of its own; give the model of the inner one.
    const model = options.model ?? (env as { readonly model?: EnvModel<number, number> }).model
    if (model === undefined) throw new OmaiError('value', "twoLevelAgent: low 'model' needs the environment's model")
    for (const g of goals) {
      const option = subgoalOption(model, model.states, g, { gamma: lowGamma })
      skills.push(model.states.map((s) => argmaxOf(option.policy(s))))
    }
  }
  const lowValues = (st: TwoLevelState, s: number): Float64Array => st.low[s] ?? new Float64Array(nG * nA)
  const choose = (st: TwoLevelState, s: number): number =>
    epsilonGreedyRow(st.high, s, nG, rateAt(epsilon, st.decisions), foldIn(st.key, st.decisions))
  const current = (st: TwoLevelState, s: number): number => st.running?.goal ?? choose(st, s)
  const lowExplores = (st: TwoLevelState, k: Key): boolean => learnt && explores(rateAt(lowEpsilon, st.steps), k)
  const lowAct = (st: TwoLevelState, s: number, gi: number, k: Key): number => {
    if (!learnt) return skills[gi]?.[s] ?? 0
    if (lowExplores(st, k)) return randomIndex(foldIn(k, 1), nA)
    return argmaxRandom(lowValues(st, s), gi * nA, nA, foldIn(k, 2))
  }
  const lowRow = (st: TwoLevelState, s: number, gi: number): Float64Array =>
    lowValues(st, s).subarray(gi * nA, (gi + 1) * nA)
  const bestHigh = (high: Float64Array, s: number): number => {
    let m = Number.NEGATIVE_INFINITY
    for (let g = 0; g < nG; g++) m = Math.max(m, high[s * nG + g] ?? 0)
    return m
  }
  const best = (st: TwoLevelState, s: number): number => {
    let top = 0
    for (let g = 1; g < nG; g++) if ((st.high[s * nG + g] ?? 0) > (st.high[s * nG + top] ?? 0)) top = g
    return top
  }
  const greedyAction = (st: TwoLevelState, s: number, gi: number): number =>
    learnt ? argmaxOf(lowRow(st, s, gi)) : (skills[gi]?.[s] ?? 0)
  const agent = observableAgent<TwoLevelState, O, number, TwoLevelLearnChannels, TwoLevelActChannels>({
    name: 'twoLevelAgent',
    config: { subgoals: [...goals], horizon, low: options.low, gamma, relabel, nStates: nS } as Json,
    metrics: {
      tdError: { description: 'TD error of the last subgoal update' },
      pursuitLength: { description: 'steps of the last pursuit to end' },
      meanPursuitLength: { description: 'steps per subgoal choice so far' },
    },
    init: (k) => ({
      nStates: nS,
      nSubgoals: nG,
      nActions: nA,
      high: filled(nS * nG, options.initialValue ?? 0),
      highVisits: new Float64Array(nS * nG),
      // Bottom values start at 0, above every true value (-1 per step), so untried moves look best: optimism explores.
      low: learnt ? Array.from({ length: nS }, () => new Float64Array(nG * nA)) : [],
      steps: 0,
      episodes: 0,
      decisions: 0,
      key: foldIn(k, 0x32346c76),
      tdError: 0,
      lastLength: 0,
    }),
    channels: { learn: learnChannels, act: actChannels },
    decide: (st, obs, k, step) => {
      const s = coding.encode(obs)
      const goal = step('subgoal', () => current(st, s))
      const fresh = st.running === undefined
      return {
        action: step('action', () => lowAct(st, s, goal(), k)),
        channels: {
          'act/subgoal': step('act/subgoal', () => goals[goal()] ?? 0),
          'act/new-subgoal': step('act/new-subgoal', () => Number(fresh)),
          // The draw `choose` explores with.
          'act/explored-subgoal': step('act/explored-subgoal', () =>
            Number(fresh && explores(rateAt(epsilon, st.decisions), foldIn(st.key, st.decisions))),
          ),
          'act/subgoal-values': step('act/subgoal-values', () => fromVector(row(st.high, s, nG))),
          'act/values': step('act/values', () => fromVector(lowRow(st, s, goal()))),
          'act/probabilities': step('act/probabilities', () =>
            learnt
              ? fromVector(
                  epsilonGreedyProbabilities(lowRow(st, s, goal()), rateAt(lowEpsilon, st.steps), { ties: 'random' }),
                )
              : fromVector(toFlat(oneHot(skills[goal()]?.[s] ?? 0, nA))),
          ),
          'act/explored': step('act/explored', () => Number(lowExplores(st, k))),
        },
      }
    },
    report: (st, t) => ({
      'learn/subgoal-values': () => tableTensor(st.high, nS, nG),
      'learn/low-values': () => tableTensor(lowValues(st, coding.encode(t.observation)), nG, nA),
      'learn/td-error': () => st.tdError,
      'learn/pursuit-length': () => st.lastLength,
      'learn/epsilon': () => rateAt(epsilon, st.decisions),
    }),
    greedy: (st, obs) => {
      const s = coding.encode(obs)
      return greedyAction(st, s, st.running?.goal ?? best(st, s))
    },
    learn: (st, t) => {
      const s = coding.encode(t.observation)
      const s2 = coding.encode(t.nextObservation)
      const gi = current(st, s)
      let low = st.low
      if (learnt) {
        // The move teaches every subgoal at once, as if each had been the one pursued: reaching it pays 0 and every
        // other move costs 1 (a step that ends the episode bootstraps from nothing).
        const row = lowValues(st, s).slice()
        const next = lowValues(st, s2)
        for (let h = relabel === 'all-goals' ? 0 : gi; h < (relabel === 'all-goals' ? nG : gi + 1); h++) {
          let ahead = Number.NEGATIVE_INFINITY
          for (let a = 0; a < nA; a++) ahead = Math.max(ahead, next[h * nA + a] ?? 0)
          const target = goals[h] === s2 ? 0 : -1 + (t.terminated ? 0 : lowGamma * ahead)
          const i = h * nA + t.action
          row[i] = (row[i] ?? 0) + lowAlpha * (target - (row[i] ?? 0))
        }
        const rows = st.low.slice()
        rows[s] = row
        low = rows
      }
      const run: RunningSubgoal = st.running ?? { goal: gi, start: s, reward: 0, discount: 1, length: 0 }
      const acc: RunningSubgoal = {
        ...run,
        reward: run.reward + run.discount * t.reward,
        discount: run.discount * gamma,
        length: run.length + 1,
      }
      const ended = t.terminated || t.truncated
      const stop = ended || goals[gi] === s2 || acc.length >= horizon
      const base = { ...st, low, steps: st.steps + 1, episodes: st.episodes + (ended ? 1 : 0) }
      if (!stop) return { ...base, running: acc }
      // SMDP Q-learning: the whole pursuit is one transition of the top level.
      const high = st.high.slice()
      const visits = st.highVisits.slice()
      const at = acc.start * nG + gi
      visits[at] = (visits[at] ?? 0) + 1
      const target = acc.reward + (t.terminated ? 0 : acc.discount * bestHigh(st.high, s2))
      const delta = target - (high[at] ?? 0)
      high[at] = (high[at] ?? 0) + stepSizeAt(alpha, visits[at] ?? 1) * delta
      const { running: _done, ...rest } = base
      return { ...rest, high, highVisits: visits, tdError: delta, decisions: st.decisions + 1, lastLength: acc.length }
    },
    stats: (st) => ({
      tdError: st.tdError,
      pursuitLength: st.lastLength,
      meanPursuitLength: st.steps / Math.max(st.decisions, 1),
    }),
  })
  const rollout: TwoLevelAgent<O>['rollout'] = (st, runEnv, o = {}) => {
    const maxSteps = o.maxSteps ?? 1000
    const k = o.key ?? foldIn(st.key, 0x726f6c6c)
    const first = o.start === undefined ? runEnv.reset(k) : undefined
    let state = o.start ?? (first?.state as number)
    let s = o.start === undefined ? coding.encode(first?.observation as O) : o.start
    const path = [s]
    const chosen: number[] = []
    let t = 0
    let done = false
    while (t < maxSteps && !done) {
      const gi = best(st, s)
      chosen.push(goals[gi] ?? s)
      for (let tau = 0; tau < horizon && t < maxSteps; tau++) {
        const step = runEnv.step(state, greedyAction(st, s, gi), foldIn(k, t + 1))
        state = step.state
        s = coding.encode(step.observation)
        path.push(s)
        t += 1
        done = step.terminated || step.truncated
        if (done || s === goals[gi]) break
      }
    }
    return { path, chosen }
  }
  // `withObservables` gives an observable agent; this gives it the walk back, in the types as in the value.
  const walking = <LC, QC>(
    inner: ObservableAgent<TwoLevelState, O, number, TwoLevelLearnChannels, TwoLevelActChannels, LC, QC>,
  ): TwoLevelAgent<O, LC, QC> => ({
    ...inner,
    rollout,
    withObservables<
      const U extends ChannelChoices<TwoLevelLearnChannels> = NoAgentChannels,
      const W extends ChannelChoices<TwoLevelActChannels> = NoAgentChannels,
    >(
      this: TwoLevelAgent<O, LC, QC>,
      choices: {
        readonly learn?: WrittenChoices<U, TwoLevelLearnChannels>
        readonly act?: WrittenChoices<W, TwoLevelActChannels>
      },
    ): TwoLevelAgent<O, U, W> {
      // What a copy of this agent changed goes with it, as it does in `observableAgent`.
      const { withObservables: _own, rollout: _walk, ...changed } = this
      return walking<U, W>({ ...inner, ...changed }.withObservables<U, W>(choices))
    },
  })
  return walking(agent)
}

/**
 * The top-level values of a two-level agent state as rows `[state][subgoal]`.
 *
 * @param state - The agent state.
 * @returns `Q[s][g]`, the value of pursuing subgoal `g` in state `s`.
 * @concept options-framework
 * @index function Top-level subgoal values of a two-level agent.
 * @example
 * ```ts
 * import { subgoalValues, twoLevelAgent } from 'omai-engine/agents'
 * import { makeCliffWalking } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = twoLevelAgent(makeCliffWalking(), { subgoals: [3, 47], horizon: 5, low: 'learnt' })
 * subgoalValues(agent.init(key(0)))[0] // => [0, 0]
 * ```
 */
export function subgoalValues(state: TwoLevelState): number[][] {
  return nested(state.high, state.nStates, state.nSubgoals)
}
