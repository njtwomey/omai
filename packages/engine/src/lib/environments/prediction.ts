/**
 * The test beds of prediction and off-policy learning, each carrying the truth it is used to check: the random walk of
 * Sutton and Barto (the 5-, 19- and 1000-state chains, whose true values under the random policy are known), Baird's
 * counterexample (seven states, linear features and the weights that make semi-gradient off-policy TD diverge, whose
 * true values are all zero) and the one-state process of Example 5.5, where ordinary importance sampling has infinite
 * variance and weighted importance sampling does not.
 */

import { OmaiError } from '../base/index.ts'
import { normal as normalNoise } from '../random/index.ts'
import {
  type Env,
  type EnvDefinition,
  mdpFromEnv,
  type Outcome,
  policyEvaluation,
  type Step,
  tabularEnv,
} from '../rl/index.ts'
import { circle, line, type Scene, type SceneNode, scene, text } from '../scene/index.ts'
import { dict, discrete, int, real } from '../space/index.ts'
import { arange, toFlat } from '../tensor/index.ts'

// -------------------------------------------------------------------------------------------------- random walk

/** Options of {@link makeRandomWalk}. */
export interface RandomWalkOptions {
  /** The number of non-terminal states (default 19). */
  readonly n?: number
  /** The most states one move can jump (default 1; Sutton and Barto's 1000-state walk jumps up to 100). */
  readonly jump?: number
  /** The reward for leaving on the left (default 0; the 19-state walk of Sutton and Barto uses -1). */
  readonly leftReward?: number
  /** The reward for leaving on the right (default 1). */
  readonly rightReward?: number
}

const walkParameters = (o: RandomWalkOptions): Required<RandomWalkOptions> => ({
  n: o.n ?? 19,
  jump: o.jump ?? 1,
  leftReward: o.leftReward ?? 0,
  rightReward: o.rightReward ?? 1,
})

function renderWalk(n: number, s: number): Scene {
  const w = Math.min(60, Math.max(4, 900 / n))
  const nodes: SceneNode[] = []
  for (let i = 0; i < n; i++) {
    const r = Math.max(2, w / 2 - 2)
    nodes.push(circle(w / 2 + i * w, 40, r, { fill: i === s ? 'tab1' : 'surface', stroke: 'fg', strokeWidth: 1 }))
    if (n <= 25) nodes.push(text(w / 2 + i * w, 40, String(i), { anchor: 'middle', baseline: 'middle', size: 12 }))
    if (i + 1 < n) nodes.push(line(w / 2 + i * w + r, 40, w / 2 + (i + 1) * w - r, 40, { stroke: 'muted' }))
  }
  return scene(n * w, 80, nodes, { title: 'RandomWalk' })
}

/**
 * Sutton and Barto's random walk: a chain of `n` states from which the two actions (left, right) move one state, or up
 * to `jump` states when `jump` exceeds 1, uniformly at random; leaving the chain ends the episode with the reward of
 * that side. The walk starts in the middle. With `n = 5` and rewards 0 and 1 this is Example 6.2, with `n = 19` and
 * rewards -1 and 1 the walk of the lambda-return chapter, with `n = 1000` and `jump = 100` the walk of state
 * aggregation. Its model is exact, so {@link randomWalkValues} is the truth the learners are scored against.
 *
 * @param options - The size, jump and edge rewards.
 * @returns The environment, with its model; observations are the state index.
 * @example
 * ```ts
 * import { makeRandomWalk } from 'omai-engine/environments'
 * makeRandomWalk({ n: 5 }).model?.transitions(0, 0) // => [{ probability: 1, state: 0, reward: 0, terminated: true }]
 * ```
 */
export function makeRandomWalk(options: RandomWalkOptions = {}): Env<number, number, number> {
  const { n, jump, leftReward, rightReward } = walkParameters(options)
  const transitions = (s: number, a: number): Outcome<number>[] => {
    const direction = a === 0 ? -1 : 1
    const out: Outcome<number>[] = []
    for (let k = 1; k <= jump; k++) {
      const to = s + direction * k
      const probability = 1 / jump
      if (to < 0) out.push({ probability, state: s, reward: leftReward, terminated: true })
      else if (to >= n) out.push({ probability, state: s, reward: rightReward, terminated: true })
      else out.push({ probability, state: to, reward: 0, terminated: false })
    }
    return out
  }
  const initial = new Array<number>(n).fill(0)
  initial[Math.floor(n / 2)] = 1
  return tabularEnv({
    id: 'RandomWalk-v0',
    description: 'Drift along a chain of states to one of its two ends, where the episode pays its reward.',
    nStates: n,
    nActions: 2,
    transitions,
    initial,
    render: (s) => renderWalk(n, s),
    maxEpisodeSteps: 100 * n,
    stateLabel: 'position on the chain',
    actionLabel: 'left (0) or right (1)',
  })
}

/**
 * The true state values of the random walk under the uniformly random policy, undiscounted: for the one-step walk
 * `v(i) = leftReward + (rightReward - leftReward) (i + 1) / (n + 1)` in closed form, and for a walk with jumps by
 * solving the linear system of the exact model.
 *
 * @param options - The same options as {@link makeRandomWalk}.
 * @returns One value per state.
 * @example
 * ```ts
 * import { randomWalkValues } from 'omai-engine/environments'
 * randomWalkValues({ n: 5 }).map((v) => Math.round(v * 6)) // => [1, 2, 3, 4, 5]
 * ```
 */
export function randomWalkValues(options: RandomWalkOptions = {}): number[] {
  const { n, jump, leftReward, rightReward } = walkParameters(options)
  if (jump === 1)
    return Array.from({ length: n }, (_, i) => leftReward + ((rightReward - leftReward) * (i + 1)) / (n + 1))
  const mdp = mdpFromEnv(makeRandomWalk(options), 1)
  return policyEvaluation(mdp, new Array(n).fill([0.5, 0.5]) as number[][])
}

/**
 * RandomWalk-v0 (Sutton and Barto, Examples 6.2 and 7.1 and the 1000-state walk of Chapter 9).
 *
 * @concept environments
 * @index structure Random walk chain for prediction.
 * @example
 * ```ts
 * import { randomWalk } from 'omai-engine/environments'
 * randomWalk.create({ n: 5 }).observationSpace // => { kind: 'discrete', n: 5, label: 'position on the chain' }
 * ```
 */
export const randomWalk: EnvDefinition<number, number, number> = {
  id: 'RandomWalk-v0',
  description: 'Drift along a chain of states to one of its two ends, where the episode pays its reward.',
  options: dict({
    n: int(1, 2000, { default: 19 }),
    jump: int(1, 200, { default: 1 }),
    leftReward: real(-10, 10, { default: 0 }),
    rightReward: real(-10, 10, { default: 1 }),
  }),
  create: (options) => makeRandomWalk((options ?? {}) as RandomWalkOptions),
}

// ------------------------------------------------------------------------------------------------ maximisation bias

/** Options of {@link makeMaximisationBias}. */
export interface MaximisationBiasOptions {
  /** The number of actions in state B (default 8; at least 2). */
  readonly branches?: number
  /** The mean reward of every action at B (default -0.1). */
  readonly mean?: number
  /** The standard deviation of that reward (default 1). */
  readonly sd?: number
}

/** The environment of {@link makeMaximisationBias}: an environment that also lists the actions each state allows. */
export type MaximisationBiasEnv = Env<number, number, number> & {
  /** The actions allowed in a state: right (0) and left (1) at A, the `branches` actions at B. */
  legalActions(state: number): number[]
}

/** State A, where the episode starts. */
export const MAXIMISATION_BIAS_A = 0
/** State B, where left from A leads. */
export const MAXIMISATION_BIAS_B = 1

/**
 * The maximisation-bias example of Sutton and Barto (Example 6.7, Figure 6.5). State A (0) has two actions: right (0)
 * ends the episode with reward 0 and left (1) moves to state B (1) with reward 0. State B has `branches` actions, each
 * of which ends the episode with a reward drawn from N(`mean`, `sd`) (default N(-0.1, 1)). Every route through B is worth
 * `mean` in expectation, so with a negative mean right is the better action at A, but a learner that takes the maximum
 * over noisy estimates at B overestimates B and goes left too often. The action space has `max(2, branches)` actions;
 * `legalActions` says which of them a state allows, and an action it does not allow throws.
 *
 * @param options - The number of branches and the reward distribution at B.
 * @returns The environment; observations are the state (0 for A, 1 for B, and A again once the episode has ended).
 * @throws OmaiError with code `value` for fewer than 2 branches or a negative standard deviation, and when stepping an action the state does not allow.
 * @index function Sutton and Barto's maximisation-bias MDP with a chosen number of branches.
 * @example
 * ```ts
 * import { makeMaximisationBias } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = makeMaximisationBias({ branches: 5, sd: 0 })
 * const atB = env.step(0, 1, key(0))
 * [env.legalActions(0), env.legalActions(1), atB.state, atB.reward, env.step(1, 3, key(1)).reward] // => [[0, 1], [0, 1, 2, 3, 4], 1, 0, -0.1]
 * ```
 */
export function makeMaximisationBias(options: MaximisationBiasOptions = {}): MaximisationBiasEnv {
  const branches = options.branches ?? 8
  const mean = options.mean ?? -0.1
  const sd = options.sd ?? 1
  if (!(Number.isInteger(branches) && branches >= 2))
    throw new OmaiError('value', `makeMaximisationBias: branches must be an integer of at least 2, got ${branches}`)
  if (!(sd >= 0)) throw new OmaiError('value', `makeMaximisationBias: sd must not be negative, got ${sd}`)
  const legalActions = (state: number): number[] => toFlat(arange(state === MAXIMISATION_BIAS_A ? 2 : branches))
  const ended = (reward: number): Step<number, number> => ({
    state: MAXIMISATION_BIAS_A,
    observation: MAXIMISATION_BIAS_A,
    reward,
    terminated: true,
    truncated: false,
    info: {},
  })
  return {
    spec: {
      id: 'MaximisationBias-v0',
      description: 'Sutton and Barto, Example 6.7: where the maximum of noisy values misleads.',
    },
    observationSpace: discrete(2, { label: 'state A (0) or B (1)' }),
    actionSpace: discrete(Math.max(2, branches), { label: 'at A: right (0), left (1); at B: one of the branches' }),
    reset: () => ({ state: MAXIMISATION_BIAS_A, observation: MAXIMISATION_BIAS_A, info: {} }),
    step: (state, action, k) => {
      if (!legalActions(state).includes(action))
        throw new OmaiError('value', `MaximisationBias: action ${action} is not allowed in state ${state}`)
      if (state === MAXIMISATION_BIAS_A) {
        if (action === 1)
          return {
            state: MAXIMISATION_BIAS_B,
            observation: MAXIMISATION_BIAS_B,
            reward: 0,
            terminated: false,
            truncated: false,
            info: {},
          }
        return ended(0)
      }
      return ended(mean + sd * (normalNoise(k, []).data[0] ?? 0))
    },
    render: (state) =>
      scene(
        160,
        60,
        [
          circle(30, 30, 18, { fill: state === MAXIMISATION_BIAS_A ? 'tab1' : 'surface', stroke: 'fg' }),
          text(30, 30, 'A', { anchor: 'middle', baseline: 'middle', size: 14 }),
          circle(110, 30, 18, { fill: state === MAXIMISATION_BIAS_B ? 'tab1' : 'surface', stroke: 'fg' }),
          text(110, 30, 'B', { anchor: 'middle', baseline: 'middle', size: 14 }),
          line(48, 30, 92, 30, { stroke: 'muted' }),
        ],
        { title: 'MaximisationBias' },
      ),
    legalActions,
  }
}

/**
 * MaximisationBias-v0 (Sutton and Barto, Example 6.7).
 *
 * @concept environments
 * @index structure The maximisation-bias MDP, where Q-learning overestimates.
 * @example
 * ```ts
 * import { maximisationBias } from 'omai-engine/environments'
 * maximisationBias.create({ branches: 3 }).actionSpace // => { kind: 'discrete', n: 3, label: 'at A: right (0), left (1); at B: one of the branches' }
 * ```
 */
export const maximisationBias: EnvDefinition<number, number, number> = {
  id: 'MaximisationBias-v0',
  description: 'Sutton and Barto, Example 6.7: where the maximum of noisy values misleads.',
  options: dict({
    branches: int(2, 1000, { default: 8 }),
    mean: real(-10, 10, { default: -0.1 }),
    sd: real(0, 10, { default: 1 }),
  }),
  create: (options) => makeMaximisationBias((options ?? {}) as MaximisationBiasOptions),
}

// ------------------------------------------------------------------------------------------------------- Baird

/** The linear features of Baird's counterexample: seven states, eight weights (`2 w_i + w_7`, and `w_6 + 2 w_7`). */
export const BAIRD_FEATURES: readonly (readonly number[])[] = Array.from({ length: 7 }, (_, s) =>
  Array.from({ length: 8 }, (_, j) => (s < 6 ? (j === s ? 2 : j === 7 ? 1 : 0) : j === 6 ? 1 : j === 7 ? 2 : 0)),
)

/** The behaviour policy of Baird's counterexample over (dashed, solid): the dashed action six times in seven. */
export const BAIRD_BEHAVIOUR: readonly number[] = [6 / 7, 1 / 7]

/** The target policy of Baird's counterexample: the solid action, always. */
export const BAIRD_TARGET: readonly number[] = [0, 1]

/** The initial weights of the usual demonstration. */
export const BAIRD_INITIAL_WEIGHTS: readonly number[] = [1, 1, 1, 1, 1, 1, 10, 1]

/** The discount of the usual demonstration. */
export const BAIRD_GAMMA = 0.99

/** What Baird's counterexample is run to show. */
export interface BairdTruth {
  /** The true values of the target policy: zero in every state (every reward is zero). */
  readonly values: readonly number[]
  /** The weights that represent them exactly: all zero. */
  readonly exactWeights: readonly number[]
  /** The discount. */
  readonly gamma: number
  /** Semi-gradient off-policy TD(0) diverges from {@link BAIRD_INITIAL_WEIGHTS}, though the values are representable. */
  readonly divergesUnderSemiGradientTd: true
}

/** The truth carried by Baird's counterexample. */
export const BAIRD_TRUTH: BairdTruth = {
  values: new Array<number>(7).fill(0),
  exactWeights: new Array<number>(8).fill(0),
  gamma: BAIRD_GAMMA,
  divergesUnderSemiGradientTd: true,
}

function renderBaird(s: number): Scene {
  const nodes: SceneNode[] = []
  for (let i = 0; i < 7; i++) {
    const x = 60 + (i < 6 ? i * 70 : 175)
    const y = i < 6 ? 40 : 140
    nodes.push(circle(x, y, 24, { fill: i === s ? 'tab1' : 'surface', stroke: 'fg', strokeWidth: 1 }))
    nodes.push(text(x, y, i < 6 ? `2w${i}+w7` : 'w6+2w7', { anchor: 'middle', baseline: 'middle', size: 11 }))
  }
  return scene(480, 180, nodes, { title: "Baird's counterexample" })
}

/**
 * Baird's counterexample (Baird 1995; Sutton and Barto, Example 11.1): seven states and two actions, the dashed action
 * (0) moving to one of the six upper states uniformly and the solid action (1) to the lower state, with every reward
 * zero and no termination. Used with the linear features {@link BAIRD_FEATURES}, the behaviour policy
 * {@link BAIRD_BEHAVIOUR} and the target {@link BAIRD_TARGET}, off-policy semi-gradient TD(0) diverges for any positive
 * step size although the true values (all zero) are representable; gradient-TD and emphatic-TD methods converge.
 * Episodes start in a uniformly random state and are cut after 1000 steps.
 *
 * @returns The environment, with its model.
 * @example
 * ```ts
 * import { makeBairdCounterexample } from 'omai-engine/environments'
 * makeBairdCounterexample().model?.transitions(0, 1) // => [{ probability: 1, state: 6, reward: 0, terminated: false }]
 * ```
 */
export function makeBairdCounterexample(): Env<number, number, number> {
  const transitions = (_s: number, a: number): Outcome<number>[] =>
    a === 1
      ? [{ probability: 1, state: 6, reward: 0, terminated: false }]
      : Array.from({ length: 6 }, (_, i) => ({ probability: 1 / 6, state: i, reward: 0, terminated: false }))
  return tabularEnv({
    id: 'BairdCounterexample-v0',
    description: 'Seven states with linear features on which off-policy semi-gradient TD diverges.',
    nStates: 7,
    nActions: 2,
    transitions,
    initial: new Array<number>(7).fill(1 / 7),
    render: renderBaird,
    maxEpisodeSteps: 1000,
    stateLabel: 'one of six upper states or the lower state',
    actionLabel: 'dashed (0) or solid (1)',
  })
}

/**
 * BairdCounterexample-v0.
 *
 * @concept environments
 * @index structure Baird's off-policy divergence counterexample.
 * @example
 * ```ts
 * import { bairdCounterexample } from 'omai-engine/environments'
 * bairdCounterexample.create().actionSpace.kind // => 'discrete'
 * ```
 */
export const bairdCounterexample: EnvDefinition<number, number, number> = {
  id: 'BairdCounterexample-v0',
  description: 'Seven states with linear features on which off-policy semi-gradient TD diverges.',
  create: () => makeBairdCounterexample(),
}

// ------------------------------------------------------------------------------------- infinite variance process

/** The true value of the start state of the infinite-variance process under the always-left target policy. */
export const INFINITE_VARIANCE_VALUE = 1

/**
 * The one-state process of Sutton and Barto's Example 5.5: from its only state the left action (0) returns to the state
 * with probability 0.9 and ends the episode with reward 1 with probability 0.1, and the right action (1) ends the
 * episode with reward 0. The target policy that always goes left has value 1; the behaviour that picks uniformly makes
 * the ordinary importance-sampling estimate of that value converge to 1 with infinite variance, and the weighted one
 * converge with finite variance.
 *
 * @returns The environment, with its model.
 * @example
 * ```ts
 * import { makeInfiniteVariance } from 'omai-engine/environments'
 * makeInfiniteVariance().model?.transitions(0, 1) // => [{ probability: 1, state: 0, reward: 0, terminated: true }]
 * ```
 */
export function makeInfiniteVariance(): Env<number, number, number> {
  return tabularEnv({
    id: 'InfiniteVariance-v0',
    description: 'One state whose always-left policy is worth 1 but whose importance ratios have infinite variance.',
    nStates: 1,
    nActions: 2,
    transitions: (_s, a): Outcome<number>[] =>
      a === 0
        ? [
            { probability: 0.9, state: 0, reward: 0, terminated: false },
            { probability: 0.1, state: 0, reward: 1, terminated: true },
          ]
        : [{ probability: 1, state: 0, reward: 0, terminated: true }],
    initial: [1],
    render: () => scene(80, 80, [circle(40, 40, 24, { fill: 'tab1', stroke: 'fg' })], { title: 'InfiniteVariance' }),
    maxEpisodeSteps: 10_000,
    stateLabel: 'the only state',
    actionLabel: 'left (0) or right (1)',
  })
}

/**
 * InfiniteVariance-v0 (Sutton and Barto, Example 5.5).
 *
 * @concept environments
 * @index structure Infinite-variance importance sampling example.
 * @example
 * ```ts
 * import { infiniteVariance } from 'omai-engine/environments'
 * infiniteVariance.create().observationSpace.kind // => 'discrete'
 * ```
 */
export const infiniteVariance: EnvDefinition<number, number, number> = {
  id: 'InfiniteVariance-v0',
  description: 'One state whose always-left policy is worth 1 but whose importance ratios have infinite variance.',
  create: () => makeInfiniteVariance(),
}
