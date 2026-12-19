/**
 * Goal-conditioned reaching tasks for hindsight experience replay: a point in the unit square that moves in small steps
 * towards a goal drawn anew each episode, and the bit-flipping task of the hindsight paper, where an action flips one of
 * n bits to match a goal string. The reward is sparse (0 on reaching the goal, -1 otherwise) and the observation carries
 * the position (or the bits), then the goal, so a goal-conditioned agent reads both; the environments also export what
 * relabelling needs (the achieved goal of an observation, the reward a goal would have paid, the success test) and
 * the truth (the fewest steps from a start to a goal).
 */

import { clamp, OmaiError } from '../base/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import type { Env, EnvDefinition } from '../rl/index.ts'
import { circle, line, rect, scene } from '../scene/index.ts'
import { box, dict, discrete, int, real } from '../space/index.ts'
import { type TensorLike, toVector } from '../tensor/index.ts'

/** Options of {@link makeReachGoal}. */
export interface ReachGoalOptions {
  /** The length of one move (default 0.1). */
  readonly stepSize?: number
  /** The distance from the goal that counts as reaching it (default 0.075, a little over half the diagonal of a step so that every goal can be reached). */
  readonly tolerance?: number
  /** The steps allowed per episode (default 30). */
  readonly horizon?: number
  /** The least distance between the start and the goal (default 0): large values make the reward rare. */
  readonly minDistance?: number
}

/** The state of the reaching task: the position and the goal. */
export interface ReachGoalState {
  readonly position: readonly [number, number]
  readonly goal: readonly [number, number]
  readonly t: number
}

const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

/**
 * The achieved goal of an observation `[x, y, gx, gy]`: the position, the part of the observation a goal can name.
 *
 * @param observation - The observation.
 * @returns `[x, y]`.
 * @example
 * ```ts
 * import { achievedGoal } from 'omai-engine/environments'
 * achievedGoal([0.1, 0.2, 0.9, 0.8]) // => [0.1, 0.2]
 * ```
 */
export function achievedGoal(observation: TensorLike): [number, number] {
  const observationFlat = toVector(observation, 'achievedGoal')
  return [observationFlat[0] ?? 0, observationFlat[1] ?? 0]
}

/**
 * The desired goal of an observation `[x, y, gx, gy]`.
 *
 * @param observation - The observation.
 * @returns `[gx, gy]`.
 * @example
 * ```ts
 * import { desiredGoal } from 'omai-engine/environments'
 * desiredGoal([0.1, 0.2, 0.9, 0.8]) // => [0.9, 0.8]
 * ```
 */
export function desiredGoal(observation: TensorLike): [number, number] {
  const observationFlat = toVector(observation, 'desiredGoal')
  return [observationFlat[2] ?? 0, observationFlat[3] ?? 0]
}

/**
 * Whether an achieved goal is within the tolerance of a desired one.
 *
 * @param achieved - Where the point is.
 * @param desired - The goal.
 * @param tolerance - The distance that counts (default 0.075, a little over half the diagonal of a step so that every goal can be reached).
 * @returns Whether the goal is reached.
 * @example
 * ```ts
 * import { goalReached } from 'omai-engine/environments'
 * goalReached([0.5, 0.5], [0.52, 0.5]) // => true
 * ```
 */
export function goalReached(achieved: TensorLike, desired: TensorLike, tolerance = 0.075): boolean {
  const desiredFlat = toVector(desired, 'goalReached')
  const achievedFlat = toVector(achieved, 'goalReached')
  return (
    Math.hypot((achievedFlat[0] ?? 0) - (desiredFlat[0] ?? 0), (achievedFlat[1] ?? 0) - (desiredFlat[1] ?? 0)) <=
    tolerance
  )
}

/**
 * The sparse reward a goal would have paid for an achieved position: 0 when reached, -1 otherwise. Hindsight
 * relabelling recomputes rewards with this function after swapping the goal.
 *
 * @param achieved - Where the point is.
 * @param desired - The goal.
 * @param tolerance - The distance that counts (default 0.075, a little over half the diagonal of a step so that every goal can be reached).
 * @returns 0 or -1.
 * @example
 * ```ts
 * import { goalReward } from 'omai-engine/environments'
 * goalReward([0, 0], [1, 1]) // => -1
 * ```
 */
export function goalReward(achieved: TensorLike, desired: TensorLike, tolerance = 0.075): number {
  const desiredFlat = toVector(desired, 'goalReward')
  const achievedFlat = toVector(achieved, 'goalReward')
  return goalReached(achievedFlat, desiredFlat, tolerance) ? 0 : -1
}

/**
 * The fewest moves that take a point from a start to within the tolerance of a goal on the lattice of moves (the
 * truth a reaching policy is scored against; walls of the square are ignored, which only matters at the edge).
 *
 * @param from - The start.
 * @param to - The goal.
 * @param options - The step size and tolerance.
 * @returns The number of moves.
 * @example
 * ```ts
 * import { reachGoalOptimalSteps } from 'omai-engine/environments'
 * reachGoalOptimalSteps([0.5, 0.5], [0.8, 0.5]) // => 3
 * ```
 */
export function reachGoalOptimalSteps(from: TensorLike, to: TensorLike, options: ReachGoalOptions = {}): number {
  const toFlat = toVector(to, 'reachGoalOptimalSteps')
  const fromFlat = toVector(from, 'reachGoalOptimalSteps')
  const h = options.stepSize ?? 0.1
  const tol = options.tolerance ?? 0.075
  const dx = ((toFlat[0] ?? 0) - (fromFlat[0] ?? 0)) / h
  const dy = ((toFlat[1] ?? 0) - (fromFlat[1] ?? 0)) / h
  const reach = tol / h
  let best = Number.POSITIVE_INFINITY
  const span = Math.ceil(Math.abs(dx) + Math.abs(dy) + reach) + 1
  for (let i = -span; i <= span; i++) {
    for (let j = -span; j <= span; j++) {
      if (Math.hypot(dx - i, dy - j) <= reach + 1e-9) best = Math.min(best, Math.abs(i) + Math.abs(j))
    }
  }
  return best
}

/**
 * The reaching task as an environment: the observation `[x, y, gx, gy]`, four moves (up, right, down, left) of one step
 * length, reward 0 on reaching the goal (which ends the episode) and -1 otherwise, and a horizon after which the episode
 * is truncated. Start and goal are drawn uniformly from the unit square at each reset, so a policy must be conditioned
 * on the goal, and a random walk reaches a distant goal rarely: the setting in which relabelling failed episodes with the
 * goals they did reach teaches what the sparse reward cannot.
 *
 * @param options - Step size, tolerance, horizon and the least start-goal distance.
 * @returns The environment.
 * @example
 * ```ts
 * import { makeReachGoal } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * makeReachGoal().reset(key(0)).observation.length // => 4
 * ```
 */
export function makeReachGoal(options: ReachGoalOptions = {}): Env<ReachGoalState, readonly number[], number> {
  const h = options.stepSize ?? 0.1
  const tol = options.tolerance ?? 0.075
  const horizon = options.horizon ?? 30
  const minDistance = options.minDistance ?? 0
  const observe = (s: ReachGoalState): readonly number[] => [...s.position, ...s.goal]
  return {
    spec: {
      id: 'ReachGoal-v0',
      description: 'Move a point to a goal drawn at each reset; the reward is 0 on reaching it and -1 otherwise.',
      maxEpisodeSteps: horizon,
    },
    observationSpace: box(0, 1, [4], { label: 'position then goal' }),
    actionSpace: discrete(4, { label: 'up (0), right (1), down (2), left (3)' }),
    reset: (k: Key) => {
      // Redraw the goal until it is far enough from the start (the far corner after 100 tries, which always is).
      let u = uniform(k, [4]).data
      for (
        let attempt = 1;
        attempt < 100 && Math.hypot((u[2] ?? 0) - (u[0] ?? 0), (u[3] ?? 0) - (u[1] ?? 0)) < minDistance;
        attempt++
      ) {
        const v = uniform(foldIn(k, attempt), [2]).data
        u = Float64Array.of(u[0] ?? 0, u[1] ?? 0, v[0] ?? 0, v[1] ?? 0)
      }
      const state: ReachGoalState = {
        position: [u[0] ?? 0, u[1] ?? 0],
        goal: [u[2] ?? 0, u[3] ?? 0],
        t: 0,
      }
      return { state, observation: observe(state), info: {} }
    },
    step: (s, action) => {
      const [dx, dy] = MOVES[action] ?? [0, 0]
      const position: [number, number] = [clamp(s.position[0] + h * dx, 0, 1), clamp(s.position[1] + h * dy, 0, 1)]
      const state: ReachGoalState = { position, goal: s.goal, t: s.t + 1 }
      const success = goalReached(position, s.goal, tol)
      return {
        state,
        observation: observe(state),
        reward: success ? 0 : -1,
        terminated: success,
        truncated: false,
        info: { success: success ? 1 : 0 },
      }
    },
    render: (s) =>
      scene(
        200,
        200,
        [
          rect(0, 0, 200, 200, { fill: 'surface', stroke: 'fg' }),
          circle(s.goal[0] * 200, (1 - s.goal[1]) * 200, tol * 200, { fill: 'tab2', stroke: 'fg' }),
          circle(s.position[0] * 200, (1 - s.position[1]) * 200, 5, { fill: 'tab1', stroke: 'fg' }),
          line(s.position[0] * 200, (1 - s.position[1]) * 200, s.goal[0] * 200, (1 - s.goal[1]) * 200, {
            stroke: 'muted',
          }),
        ],
        { title: 'ReachGoal' },
      ),
    observe,
  }
}

/**
 * ReachGoal-v0.
 *
 * @concept environments
 * @index structure Goal-reaching task with sparse reward.
 * @example
 * ```ts
 * import { reachGoal } from 'omai-engine/environments'
 * reachGoal.create().spec.maxEpisodeSteps // => 30
 * ```
 */
export const reachGoal: EnvDefinition<ReachGoalState, readonly number[], number> = {
  id: 'ReachGoal-v0',
  description: 'Move a point to a goal drawn at each reset; the reward is 0 on reaching it and -1 otherwise.',
  options: dict({
    stepSize: real(0.01, 0.5, { default: 0.1 }),
    tolerance: real(0.01, 0.5, { default: 0.075 }),
    horizon: int(1, 10_000, { default: 30 }),
    minDistance: real(0, 1.4, { default: 0 }),
  }),
  create: (options) => makeReachGoal((options ?? {}) as ReachGoalOptions),
}

// ------------------------------------------------------------------------------------------------ bit flipping

/** Options of {@link makeBitFlipping}. */
export interface BitFlippingOptions {
  /** The number of bits (and of actions). */
  readonly n: number
  /** The steps allowed per episode (default `n`, the number of flips that always suffices). */
  readonly maxSteps?: number
}

/** The state of the bit-flipping task: the bits, the goal bits and the steps taken. */
export interface BitFlippingState {
  readonly bits: readonly number[]
  readonly goal: readonly number[]
  readonly t: number
}

/**
 * The fewest flips that turn the bits of an observation `[bits..., goal...]` into its goal: their Hamming distance, and
 * the number of steps an optimal policy takes (it never undoes a flip).
 *
 * @param observation - The observation of {@link makeBitFlipping}, bits then goal.
 * @returns The number of bits that differ from the goal.
 * @example
 * ```ts
 * import { bitFlippingDistance } from 'omai-engine/environments'
 * bitFlippingDistance([1, 0, 1, 0, 0, 0]) // => 2
 * ```
 */
export function bitFlippingDistance(observation: TensorLike): number {
  const observationFlat = toVector(observation, 'bitFlippingDistance')
  const n = Math.floor(observationFlat.length / 2)
  let differ = 0
  for (let i = 0; i < n; i++) if ((observationFlat[i] ?? 0) !== (observationFlat[n + i] ?? 0)) differ += 1
  return differ
}

/**
 * The bit-flipping environment (Andrychowicz et al. 2017), the canonical benchmark of hindsight experience replay: the
 * state is `n` bits and the goal another `n` bits, drawn at each reset (the bits uniformly, the goal uniformly among the
 * strings that differ from them, so no episode starts solved). The observation is the bits followed by the goal, which
 * is the default goal layout of `relabelEpisode` (the first half achieved, the second desired); action `i` flips bit
 * `i`; the reward is -1 on every step except the one that makes the bits equal the goal, which pays 0 and ends the
 * episode (`terminated`); an episode that has not succeeded after `maxSteps` steps is truncated. A random policy
 * succeeds with probability about `maxSteps / 2^n` per episode, so for more than a dozen bits the reward is almost
 * never seen without relabelling.
 *
 * @param options - The number of bits and the step limit.
 * @returns The environment.
 * @throws OmaiError with code `value` when `n` or `maxSteps` is not a positive integer.
 * @concept environments
 * @reference Andrychowicz et al. (2017), Hindsight experience replay.
 * @index function The bit-flipping goal-conditioned environment, the benchmark of hindsight replay.
 * @example
 * ```ts
 * import { makeBitFlipping } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = makeBitFlipping({ n: 4 })
 * const start = env.reset(key(0))
 * start.observation.length // => 8
 * env.step(start.state, 0, key(1)).reward // => -1
 * ```
 */
export function makeBitFlipping(options: BitFlippingOptions): Env<BitFlippingState, readonly number[], number> {
  const { n } = options
  if (!(Number.isInteger(n) && n >= 1))
    throw new OmaiError('value', `makeBitFlipping: n must be a positive integer, got ${n}`)
  const maxSteps = options.maxSteps ?? n
  if (!(Number.isInteger(maxSteps) && maxSteps >= 1))
    throw new OmaiError('value', `makeBitFlipping: maxSteps must be a positive integer, got ${maxSteps}`)
  const observe = (s: BitFlippingState): readonly number[] => [...s.bits, ...s.goal]
  const cell = 24
  return {
    spec: {
      id: 'BitFlipping-v0',
      description: `Flip bits one at a time to match a goal string of ${n} bits; the reward is 0 on the match and -1 otherwise.`,
      maxEpisodeSteps: maxSteps,
      deterministic: true,
    },
    observationSpace: box(0, 1, [2 * n], { label: 'bits then goal' }),
    actionSpace: discrete(n, { label: 'the bit to flip' }),
    reset: (k: Key) => {
      const bits = uniform(foldIn(k, 0), [n]).data.map((u) => (u < 0.5 ? 1 : 0))
      // The set of bits to flip is uniform over the non-empty subsets: draw subsets until one is not empty.
      let flips = uniform(foldIn(k, 1), [n]).data.map((u) => (u < 0.5 ? 1 : 0))
      for (let attempt = 2; attempt < 64 && flips.every((f) => f === 0); attempt++)
        flips = uniform(foldIn(k, attempt), [n]).data.map((u) => (u < 0.5 ? 1 : 0))
      if (flips.every((f) => f === 0)) flips = flips.map((_, i) => (i === 0 ? 1 : 0))
      const state: BitFlippingState = {
        bits: Array.from(bits),
        goal: Array.from(bits, (b, i) => (flips[i] === 1 ? 1 - b : b)),
        t: 0,
      }
      return { state, observation: observe(state), info: {} }
    },
    step: (s, action) => {
      const bits = s.bits.map((b, i) => (i === action ? 1 - b : b))
      const state: BitFlippingState = { bits, goal: s.goal, t: s.t + 1 }
      const success = bits.every((b, i) => b === s.goal[i])
      return {
        state,
        observation: observe(state),
        reward: success ? 0 : -1,
        terminated: success,
        truncated: !success && state.t >= maxSteps,
        info: { success: success ? 1 : 0 },
      }
    },
    render: (s) =>
      scene(
        n * cell,
        2 * cell,
        [
          ...s.bits.map((b, i) => rect(i * cell, 0, cell, cell, { fill: b === 1 ? 'tab1' : 'surface', stroke: 'fg' })),
          ...s.goal.map((b, i) =>
            rect(i * cell, cell, cell, cell, { fill: b === 1 ? 'tab2' : 'surface', stroke: 'fg' }),
          ),
        ],
        { title: 'BitFlipping' },
      ),
    observe,
  }
}

/**
 * BitFlipping-v0.
 *
 * @concept environments
 * @index structure Bit-flipping goal task.
 * @example
 * ```ts
 * import { bitFlipping } from 'omai-engine/environments'
 * bitFlipping.create({ n: 6 }).spec.maxEpisodeSteps // => 6
 * ```
 */
export const bitFlipping: EnvDefinition<BitFlippingState, readonly number[], number> = {
  id: 'BitFlipping-v0',
  description: 'Flip bits one at a time to match a goal string; the reward is 0 on the match and -1 otherwise.',
  options: dict({ n: int(1, 64, { default: 8 }) }),
  create: (options) => makeBitFlipping({ n: Number(options?.['n'] ?? 8) }),
}
