/**
 * Episodic tabular exploration agents: R-max, UCB-VI and posterior sampling (PSRL). Each keeps a table of visit counts,
 * builds a model of the environment from it at the start of every episode (an optimistic one for the first two, a draw
 * from the posterior for the third), plans in it for the episode's horizon by backward induction and follows that
 * step-dependent plan until the episode ends. They sit on the {@link Agent} contract, so `trainAgent` runs them beside
 * the other learners, and what they learn from is the count table of `rl/counts`. Each has typed, opt-in channels: the
 * counts, the model planned in and the plan after a step, and the state, step, planned value and tries behind an action.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  addTransition,
  type FiniteHorizonPlan,
  finiteHorizonValueIteration,
  type LearnReport,
  mdpFromCounts,
  type ObservableAgent,
  observableAgent,
  qFromV,
  rmaxMdp,
  samplePosteriorMdp,
  type TabularMdp,
  type Transition,
  type TransitionCounts,
  transitionCounts,
} from '../rl/index.ts'
import {
  add,
  cast,
  div,
  fromStorage,
  fromVector,
  greater,
  matmul,
  maximum,
  mul,
  primalOf,
  sqrt,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  type RealSteps,
  type Steps,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { type TabularCodingOptions, type TabularEnvLike, tabularCoding } from './_tabular.ts'

/** Options every episodic exploration agent takes. */
export interface EpisodicExplorationOptions<O> extends TabularCodingOptions<O> {
  /** The steps of an episode (the plan is made for this many steps). */
  readonly horizon: number
}

/** The state of an episodic exploration agent. */
export interface EpisodicExplorationState {
  /** What has been seen so far. */
  readonly counts: TransitionCounts
  /** The model this episode is planned in (for R-max it has one extra, absorbing state). */
  readonly model: TabularMdp
  /** The plan of this episode: `policy[h][s]` and the model's values. */
  readonly plan: FiniteHorizonPlan
  /** Steps taken in this episode. */
  readonly step: number
  /** Episodes finished. */
  readonly episodes: number
  /** Steps taken in all. */
  readonly steps: number
  /** The key the models of the episodes are drawn from (by episode). */
  readonly key: Key
}

type ModelBuilder = {
  readonly name: string
  readonly config: Json
  /** The model to plan in, and the cap and bonus of its planner. */
  readonly build: (
    counts: TransitionCounts,
    k: Key,
  ) => {
    readonly model: TabularMdp
    readonly cap?: number
    readonly bonus?: (next: readonly number[], h: number) => Value
  }
}

/** What a step of an episodic exploration agent leaves. A new model and plan appear at the end of each episode. */
export interface EpisodicLearnChannels {
  readonly 'learn/visits': TensorSteps<'int32'>
  readonly 'learn/values': TensorSteps<'float64'>
  readonly 'learn/policy': TensorSteps<'int32'>
  readonly 'learn/rewards': TensorSteps<'float64'>
  readonly 'learn/transitions': TensorSteps<'float64'>
}

/** What lies behind an action of {@link ucbviAgent}, whose action values (with the bonus) are not kept. */
export interface EpisodicActChannels {
  readonly 'act/state': CountSteps
  readonly 'act/step': CountSteps
  readonly 'act/value': RealSteps
  readonly 'act/visits': TensorSteps<'int32'>
}

/** What lies behind an action of {@link rmaxAgent} and {@link psrlAgent}: the action values of the plan as well. */
export interface PlannedActChannels extends EpisodicActChannels {
  readonly 'act/values': TensorSteps<'float64'>
}

const learnChannels: ChannelTable<EpisodicLearnChannels> = {
  'learn/visits': stepChannels.int32('the times each action has been tried in each state', 'states', 'actions'),
  'learn/values': stepChannels.float64(
    'the value of each state at each step of the episode, by the plan in use',
    'steps',
    'states',
  ),
  'learn/policy': stepChannels.int32('the action of the plan in use at each step and state', 'steps', 'states'),
  'learn/rewards': stepChannels.float64(
    'the expected reward of each pair in the model planned in (R-max adds an absorbing state at the end)',
    'model-states',
    'actions',
  ),
  'learn/transitions': stepChannels.float64(
    'the probability of each next state in the model planned in',
    'model-states',
    'actions',
    'model-states',
  ),
}

const actChannels: ChannelTable<EpisodicActChannels> = {
  'act/state': stepChannels.integer('the state the agent is in'),
  'act/step': stepChannels.integer('the step of the episode, which the plan is read at'),
  'act/value': stepChannels.real('the value of the state at this step by the plan followed'),
  'act/visits': stepChannels.int32('the times each action has been tried in this state', 'actions'),
}

const plannedActChannels: ChannelTable<PlannedActChannels> = {
  ...actChannels,
  'act/values': stepChannels.float64('the value of each action at this step in the model planned in', 'actions'),
}

/** An episodic exploration agent apart from how it is wired to its channels. */
function episodicAgent<O>(
  env: TabularEnvLike<O>,
  options: EpisodicExplorationOptions<O>,
  who: string,
  spec: (nStates: number, nActions: number, horizon: number) => ModelBuilder,
) {
  const coding = tabularCoding(env, options, who)
  const { nStates, nActions } = coding
  const horizon = options.horizon
  if (!(Number.isInteger(horizon) && horizon >= 1))
    throw new OmaiError('value', `${who}: horizon must be a positive integer, got ${horizon}`)
  const builder = spec(nStates, nActions, horizon)
  const start = (counts: TransitionCounts, key: Key, episodes: number, steps: number): EpisodicExplorationState => {
    const { model, cap, bonus } = builder.build(counts, foldIn(key, episodes))
    const plan = finiteHorizonValueIteration(model, horizon, {
      ...(cap === undefined ? {} : { cap }),
      ...(bonus === undefined ? {} : { bonus }),
    })
    return { counts, model, plan, step: 0, episodes, steps, key }
  }
  const stepOf = (state: EpisodicExplorationState): number => Math.min(state.step, horizon - 1)
  const action = (state: EpisodicExplorationState, observation: O): number =>
    state.plan.policy[stepOf(state)]?.[coding.encode(observation)] ?? 0

  // The plan and the values of the environment's states; the model may have more (R-max's absorbing state).
  const planned = <D extends 'int32' | 'float64'>(rows: readonly (readonly number[])[], dtype: D): Tensor<D> =>
    tensor(
      rows.slice(0, horizon).map((row) => row.slice(0, nStates)),
      { dtype },
    ) as Tensor<D>
  const report = (state: EpisodicExplorationState): LearnReport<EpisodicLearnChannels> => {
    const { model } = state
    const pairs = [model.nStates, model.nActions]
    return {
      'learn/visits': () =>
        cast(fromStorage(state.counts.n, [nStates, nActions], 'float64'), 'int32') as Tensor<'int32'>,
      'learn/values': () => planned(state.plan.values, 'float64'),
      'learn/policy': () => planned(state.plan.policy, 'int32'),
      'learn/rewards': () => fromStorage(model.rewards, pairs, 'float64'),
      'learn/transitions': () => fromStorage(model.transitions, [...pairs, model.nStates], 'float64'),
    }
  }
  const decide = (state: EpisodicExplorationState, observation: O, step: Steps) => {
    const s = step('state', () => coding.encode(observation))
    const h = stepOf(state)
    return {
      state: s,
      step: h,
      action: step('action', () => action(state, observation)),
      channels: {
        'act/state': step('act/state', s),
        'act/step': step('act/step', () => h),
        'act/value': step('act/value', () => state.plan.values[h]?.[s()] ?? 0),
        'act/visits': step('act/visits', () => {
          const tries = state.counts.n.subarray(s() * nActions, (s() + 1) * nActions)
          return cast(fromVector(tries), 'int32') as Tensor<'int32'>
        }),
      },
    }
  }
  return {
    name: builder.name,
    config: builder.config,
    metrics: {
      episodes: { description: 'episodes finished' },
      pairsTried: { description: 'state-action pairs tried at least once' },
    },
    init: (k: Key) => start(transitionCounts(nStates, nActions), k, 0, 0),
    decide,
    report,
    greedy: action,
    learn: (state: EpisodicExplorationState, t: Transition<O, number>) => {
      const counts = addTransition(
        state.counts,
        coding.encode(t.observation),
        t.action,
        t.reward,
        coding.encode(t.nextObservation),
        t.terminated,
      )
      if (t.terminated || t.truncated || state.step + 1 >= horizon)
        return start(counts, state.key, state.episodes + 1, state.steps + 1)
      return { ...state, counts, step: state.step + 1, steps: state.steps + 1 }
    },
    stats: (state: EpisodicExplorationState) => ({
      episodes: state.episodes,
      pairsTried:
        toFlat(primalOf(sum(greater(fromStorage(state.counts.n, [state.counts.n.length], 'float64'), 0))))[0] ?? 0,
    }),
  }
}

/** An agent on {@link episodicAgent} whose plan is made without a bonus, so its action values follow from the model. */
function plannedAgent<O>(
  parts: ReturnType<typeof episodicAgent<O>>,
): ObservableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, PlannedActChannels> {
  const { decide, ...rest } = parts
  return observableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, PlannedActChannels>({
    ...rest,
    channels: { learn: learnChannels, act: plannedActChannels },
    decide: (state, observation, _key, step) => {
      const d = decide(state, observation, step)
      return {
        action: d.action,
        channels: {
          ...d.channels,
          'act/values': step('act/values', () => {
            const next = state.plan.values[d.step + 1] ?? []
            return fromVector(qFromV(state.model, next, 1)[d.state()] ?? [])
          }),
        },
      }
    },
  })
}

/** Options of {@link rmaxAgent}. */
export interface RmaxAgentOptions<O> extends EpisodicExplorationOptions<O> {
  /** A state-action pair counts as known after this many tries. */
  readonly visitThreshold: number
  /** The largest reward of one step. */
  readonly rMax: number
}

/**
 * R-max (Brafman and Tennenholtz 2002), episodic: pairs tried fewer than `visitThreshold` times are assumed to lead to
 * an absorbing state that pays `rMax` on every step, the known ones are as estimated, and the agent follows the
 * finite-horizon plan of that model, which sends it to the nearest pair it does not know yet and, once all are known,
 * to the best policy of the estimated model. Its exploration is directed and its action choices deterministic; its
 * `greedy` is the policy of the episode in progress.
 *
 * @param env - A tabular environment (discrete observations, or give `encode` and `nStates`).
 * @param options - The horizon, the visit threshold and the largest step reward.
 * @returns The agent; its state has the counts, the model and the plan of the episode.
 * @throws OmaiError with code `value` for a horizon that is not a positive integer or a threshold below 1.
 * @concept exploration
 * @reference Brafman and Tennenholtz (2002), R-max, a general polynomial time algorithm for near-optimal reinforcement learning.
 * @index agent R-max: optimistic absorbing model for unknown pairs, finite-horizon plan per episode.
 * @example
 * ```ts
 * import { rmaxAgent } from 'omai-engine/agents'
 * import { makeRiverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = rmaxAgent(makeRiverSwim({ n: 4 }), { horizon: 8, visitThreshold: 2, rMax: 1 })
 * agent.init(key(0)).model.nStates // => 5
 * ```
 */
export function rmaxAgent<O>(
  env: TabularEnvLike<O>,
  options: RmaxAgentOptions<O>,
): ObservableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, PlannedActChannels> {
  checkOptions('rmaxAgent', options, {
    visitThreshold: 'number',
    rMax: 'number',
    horizon: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  if (!(options.visitThreshold >= 1)) throw new OmaiError('value', 'rmaxAgent: visitThreshold must be at least 1')
  return plannedAgent(
    episodicAgent(env, options, 'rmaxAgent', (_S, _A, horizon) => ({
      name: 'r-max',
      config: { horizon, visitThreshold: options.visitThreshold, rMax: options.rMax },
      build: (counts) => ({ model: rmaxMdp(counts, { visitThreshold: options.visitThreshold, rMax: options.rMax }) }),
    })),
  )
}

/** Options of {@link ucbviAgent}. */
export interface UcbviAgentOptions<O> extends EpisodicExplorationOptions<O> {
  /** The scale `c` of the bonus. */
  readonly bonusScale: number
  /** The largest reward of one step: it caps the values and prices the pairs never tried. */
  readonly rMax: number
  /**
   * The bonus: `'hoeffding'` (default) is `c H rMax / sqrt(N)` and `'bernstein'` is `c (sqrt(Var / N) + H rMax / N)`,
   * where `Var` is the variance of the next step's value under the estimated transition probabilities, so it
   * shrinks faster where the next values hardly vary.
   */
  readonly bonus?: 'hoeffding' | 'bernstein'
}

/**
 * UCB-VI (after Azar, Osband and Munos 2017), episodic: the estimated model with an exploration bonus added to every
 * action value of the backward induction, the values cut to `rMax` times the steps left, and pairs never tried worth
 * the cap. The constants of the bonus are the caller's (`bonusScale` stands for the logarithmic factor of the bounds),
 * so the guarantees of the paper do not carry over for an arbitrary scale.
 *
 * @param env - A tabular environment (discrete observations, or give `encode` and `nStates`).
 * @param options - The horizon, the bonus scale and kind, and the largest step reward.
 * @returns The agent; its state has the counts, the model and the plan of the episode.
 * @throws OmaiError with code `value` for a horizon that is not a positive integer or a negative scale.
 * @concept exploration
 * @reference Azar, Osband and Munos (2017), Minimax regret bounds for reinforcement learning.
 * @index agent UCB-VI: empirical model plus count bonus, finite-horizon plan per episode.
 * @example
 * ```ts
 * import { ucbviAgent } from 'omai-engine/agents'
 * import { makeRiverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = ucbviAgent(makeRiverSwim({ n: 4 }), { horizon: 8, bonusScale: 0.1, rMax: 1 })
 * const state = agent.init(key(0))
 * // Nothing has been tried, so every pair is worth the cap and the first plan takes the first action.
 * [state.plan.values[0]?.[0], agent.act(state, 0, key(1))] // => [8, 0]
 * ```
 */
export function ucbviAgent<O>(
  env: TabularEnvLike<O>,
  options: UcbviAgentOptions<O>,
): ObservableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, EpisodicActChannels> {
  checkOptions('ucbviAgent', options, {
    bonusScale: 'number',
    rMax: 'number',
    bonus: ['hoeffding', 'bernstein'],
    horizon: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  if (!(options.bonusScale >= 0)) throw new OmaiError('value', 'ucbviAgent: bonusScale must not be negative')
  const kind = options.bonus ?? 'hoeffding'
  const { decide, ...parts } = episodicAgent(env, options, 'ucbviAgent', (nS, nA, horizon) => {
    const pairs = nS * nA
    const { bonusScale: c, rMax } = options
    return {
      name: 'ucb-vi',
      config: { horizon, bonusScale: c, rMax, bonus: kind },
      build: (counts) => {
        const model = mdpFromCounts(counts, { unvisited: 'selfLoop' })
        const n = fromStorage(counts.n, [pairs], 'float64')
        const seen = greater(n, 0)
        const safe = maximum(n, 1)
        // A pair never tried is worth the largest total there is: the cap does the rest.
        const untried = horizon * rMax
        if (kind === 'hoeffding') {
          const fixed = where(seen, div(c * horizon * rMax, sqrt(safe)), untried)
          return { model, cap: rMax, bonus: () => fixed }
        }
        const probabilities = fromStorage(model.transitions, [pairs, nS], 'float64')
        return {
          model,
          cap: rMax,
          bonus: (next) => {
            const v = tensor([...next])
            const mean = matmul(probabilities, v)
            const spread = maximum(sub(matmul(probabilities, mul(v, v)), mul(mean, mean)), 0)
            const width = add(sqrt(div(spread, safe)), div(horizon * rMax, safe))
            return where(seen, mul(c, width), untried)
          },
        }
      },
    }
  })
  return observableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, EpisodicActChannels>({
    ...parts,
    channels: { learn: learnChannels, act: actChannels },
    decide: (state, observation, _key, step) => decide(state, observation, step),
  })
}

/** Options of {@link psrlAgent}. */
export interface PsrlAgentOptions<O> extends EpisodicExplorationOptions<O> {
  /** The Dirichlet prior weight on every next state (default 1). */
  readonly transitionPrior?: number
  /** The Gaussian prior on the mean reward of a pair (default mean 0, sd 1). */
  readonly rewardPrior?: { readonly mean: number; readonly sd: number }
  /** The standard deviation of the reward noise (default 1). */
  readonly noiseSd?: number
}

/**
 * Posterior sampling for reinforcement learning (Strens 2000; Osband, Russo and Van Roy 2013), episodic: at the start of
 * every episode one MDP is drawn from the posterior of the counts ({@link samplePosteriorMdp}), solved exactly over the
 * horizon, and its plan followed to the episode's end. The exploration is that of a sampled model being optimistic about
 * what it does not know, with no bonus to tune.
 *
 * @param env - A tabular environment (discrete observations, or give `encode` and `nStates`).
 * @param options - The horizon and the priors.
 * @returns The agent; its state's `model` is the MDP sampled for the episode in progress.
 * @throws OmaiError with code `value` for a horizon that is not a positive integer or a non-positive prior.
 * @concept exploration
 * @reference Osband, Russo and Van Roy (2013), (More) efficient reinforcement learning via posterior sampling.
 * @index agent PSRL: one posterior MDP per episode, solved by finite-horizon backward induction.
 * @example
 * ```ts
 * import { psrlAgent } from 'omai-engine/agents'
 * import { makeRiverSwim } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = psrlAgent(makeRiverSwim({ n: 4 }), { horizon: 8 })
 * agent.init(key(0)).plan.policy.length // => 8
 * ```
 */
export function psrlAgent<O>(
  env: TabularEnvLike<O>,
  options: PsrlAgentOptions<O>,
): ObservableAgent<EpisodicExplorationState, O, number, EpisodicLearnChannels, PlannedActChannels> {
  checkOptions('psrlAgent', options, {
    transitionPrior: 'number',
    rewardPrior: 'any',
    noiseSd: 'number',
    horizon: 'number',
    encode: 'any',
    nStates: 'number',
    nActions: 'number',
  })
  const transitionPrior = options.transitionPrior ?? 1
  const rewardPrior = options.rewardPrior ?? { mean: 0, sd: 1 }
  const noiseSd = options.noiseSd ?? 1
  if (!(transitionPrior > 0 && rewardPrior.sd > 0 && noiseSd > 0))
    throw new OmaiError('value', 'psrlAgent: the priors and the noise must be positive')
  return plannedAgent(
    episodicAgent(env, options, 'psrlAgent', (_S, _A, horizon) => ({
      name: 'psrl',
      config: { horizon, transitionPrior, rewardPrior, noiseSd },
      build: (counts, k) => ({ model: samplePosteriorMdp(counts, k, { transitionPrior, rewardPrior, noiseSd }) }),
    })),
  )
}
