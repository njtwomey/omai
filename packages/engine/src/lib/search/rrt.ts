/**
 * Rapidly exploring random trees. RRT (LaValle, 1998) grows a tree from the start: draw a configuration, find the
 * nearest node, step from it towards the draw, keep the step when it is free; it stops when the tree reaches the goal.
 * RRT* (Karaman and Frazzoli, 2011) also gives each new node the parent that makes its path shortest and rewires the
 * nodes around it through it, so the path found shortens towards the optimum as samples arrive. Each step of the
 * algorithms takes one sample, and the tree is in the state, to be drawn with `motionScene`.
 */

import { OmaiError } from '../base/index.ts'
import { Generator } from '../random/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type ObservedMessage,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  type TraceSchema,
  valueTypes,
} from '../trace/index.ts'
import { type MotionPlanResult, type MotionProblem, pointDistance } from './motion.ts'
import type { SearchRunOptions } from './problem.ts'

/** Options of {@link rrt}. */
export interface RrtOptions extends SearchRunOptions {
  /** The most samples drawn (default 5000). */
  readonly maxSamples?: number
  /** The longest step from a node towards a sample (default a twentieth of the box's diagonal). */
  readonly stepSize?: number
  /** The share of samples that are the goal itself (default 0.05). */
  readonly goalBias?: number
}

/** Options of {@link rrtStar}. */
export interface RrtStarOptions extends RrtOptions {
  /**
   * The constant of the rewiring radius `min(gamma (log n / n)^(1/d), stepSize)` for `n` nodes in `d` dimensions
   * (default 1.1 times the bound of Karaman and Frazzoli, taking the whole box as free).
   */
  readonly gamma?: number
}

/** The tree an RRT grows: the parent of node `i` is `parents[i]` (-1 at the root) and its path has length `costs[i]`. */
export interface MotionTree {
  readonly points: readonly (readonly number[])[]
  readonly parents: readonly number[]
  readonly costs: readonly number[]
}

/** The state of {@link rrtAlgorithm} and {@link rrtStarAlgorithm}. */
export interface RrtState {
  readonly tree: MotionTree
  /** Samples drawn so far. */
  readonly samples: number
  /** Samples whose step collided. */
  readonly collisions: number
  /** The closest a node has come to the goal. */
  readonly goalDistance: number
  /** The node at the goal, -1 until the tree reaches it. */
  readonly goalNode: number
  /** The best path to the goal so far (empty until there is one). */
  readonly path: readonly (readonly number[])[]
  /** Its length (Infinity until there is one). */
  readonly cost: number
  /** The last step: the sample, the node nearest to it and the node added (-1 when the step collided). */
  readonly sample: readonly number[] | null
  readonly nearest: number
  readonly added: number
  /** The nodes whose parent the last step changed (RRT* only). */
  readonly rewired: readonly number[]
  /** Whether the last step found a path or shortened it. */
  readonly improved: boolean
}

interface Growing {
  tree: { points: (readonly number[])[]; parents: number[]; costs: number[] }
  children: number[][]
  samples: number
  collisions: number
  goalDistance: number
  goalNode: number
  path: (readonly number[])[]
  cost: number
  sample: readonly number[] | null
  nearest: number
  added: number
  rewired: number[]
  improved: boolean
}

/** One record of the `extend` channel: the sample of a step and what it added. */
export type TreeExtension = {
  readonly sample: readonly number[]
  readonly nearest: number
  readonly from: readonly number[]
  /** The configuration added, null when the step collided. */
  readonly to: readonly number[] | null
  readonly node: number | null
}

/** One record of the `solution` channel: a path to the goal, when one is found or shortened. */
export type FoundRoute = { readonly path: readonly (readonly number[])[]; readonly cost: number }

/** One record of the `rewire` channel: the nodes that took a new node as their parent. */
export type TreeRewiring = { readonly via: number; readonly nodes: readonly number[] }

/** What {@link rrtAlgorithm} writes. */
export interface RrtChannels {
  readonly nodes: CountSteps
  readonly collisions: CountSteps
  readonly goalDistance: RealSteps
  readonly pathCost: RealSteps
  readonly extend: Stepped<readonly TreeExtension[]>
  readonly solution: Stepped<readonly FoundRoute[]>
}

/** What {@link rrtStarAlgorithm} writes. */
export interface RrtStarChannels extends RrtChannels {
  readonly rewire: Stepped<readonly TreeRewiring[]>
}

const points = valueTypes.list(valueTypes.real())

/**
 * The channels of {@link rrtAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { rrtChannels } from 'omai-engine/search'
 * Object.keys(rrtChannels) // => ['nodes', 'collisions', 'goalDistance', 'pathCost', 'extend', 'solution']
 * ```
 */
export const rrtChannels: ChannelTable<RrtChannels> = {
  nodes: stepChannels.integer('nodes in the tree'),
  collisions: stepChannels.integer('samples rejected because the step towards them collides'),
  goalDistance: stepChannels.real('closest a node has come to the goal', 'lower'),
  pathCost: stepChannels.real('length of the best path to the goal', 'lower'),
  extend: stepChannel(
    'the sample of the step, the nearest node and the node added',
    valueTypes.record({
      sample: points,
      nearest: valueTypes.integer(),
      from: points,
      to: valueTypes.nullable(points),
      node: valueTypes.nullable(valueTypes.integer()),
    }),
  ),
  solution: stepChannel(
    'a path to the goal, when found or shortened',
    valueTypes.record({ path: valueTypes.list(points), cost: valueTypes.real() }),
  ),
}

/**
 * The channels of {@link rrtStarAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { rrtStarChannels } from 'omai-engine/search'
 * Object.keys(rrtStarChannels).at(-1) // => 'rewire'
 * ```
 */
export const rrtStarChannels: ChannelTable<RrtStarChannels> = {
  ...rrtChannels,
  rewire: stepChannel(
    'the nodes that took the new node as their parent',
    valueTypes.record({ via: valueTypes.integer(), nodes: valueTypes.list(valueTypes.integer()) }),
  ),
}

const METRICS = {
  nodes: { description: 'nodes in the tree' },
  collisions: { description: 'samples rejected because the step towards them collides' },
  goalDistance: { description: 'closest a node has come to the goal', direction: 'lower' },
} as const

const PATH_COST = { description: 'length of the best path to the goal', direction: 'lower' } as const

const MESSAGES = {
  extend: {
    description: 'the sample of the step, the nearest node and the node added',
    payload: {
      sample: 'configuration drawn',
      nearest: 'nearest node',
      from: 'its configuration',
      to: 'configuration added, or null',
      node: 'node added, or null',
    },
  },
  solution: { description: 'a path to the goal', payload: { path: 'configurations', cost: 'length' } },
}

const RRT_SCHEMA: TraceSchema = channels({ metrics: { ...METRICS, pathCost: PATH_COST }, messages: MESSAGES })

const RRT_STAR_SCHEMA: TraceSchema = channels({
  metrics: { ...METRICS, pathCost: { ...PATH_COST, quantity: 'objective' } },
  messages: {
    ...MESSAGES,
    rewire: { description: 'nodes given a shorter path', payload: { via: 'new parent', nodes: 'nodes rewired' } },
  },
})

function observe(s: RrtState): ObservationOf<RrtStarChannels> {
  const messages: ObservedMessage<RrtStarChannels>[] = []
  if (s.sample !== null) {
    messages.push({
      kind: 'extend',
      payload: {
        sample: s.sample,
        nearest: s.nearest,
        from: s.tree.points[s.nearest] ?? [],
        to: s.added < 0 ? null : (s.tree.points[s.added] ?? null),
        node: s.added < 0 ? null : s.added,
      },
    })
  }
  if (s.rewired.length > 0) messages.push({ kind: 'rewire', payload: { via: s.added, nodes: s.rewired } })
  if (s.improved) messages.push({ kind: 'solution', payload: { path: s.path, cost: s.cost } })
  return {
    metrics: {
      nodes: s.tree.points.length,
      collisions: s.collisions,
      goalDistance: s.goalDistance,
      // There is no path, and so no length, until the tree reaches the goal.
      ...(s.goalNode < 0 ? {} : { pathCost: s.cost }),
    },
    messages,
  }
}

/** The volume of the unit ball in `d` dimensions. */
function unitBall(d: number): number {
  return d === 0 ? 1 : d === 1 ? 2 : (unitBall(d - 2) * 2 * Math.PI) / d
}

interface Settings {
  readonly maxSamples: number
  readonly stepSize: number
  readonly goalBias: number
  readonly gamma: number
}

function settings(problem: MotionProblem, options: RrtStarOptions, name: string): Settings {
  const d = problem.lower.length
  const diagonal = pointDistance(problem.lower, problem.upper)
  const volume = problem.upper.reduce((v, u, i) => v * (u - (problem.lower[i] ?? 0)), 1)
  const maxSamples = options.maxSamples ?? 5000
  const stepSize = options.stepSize ?? diagonal / 20
  const goalBias = options.goalBias ?? 0.05
  const gamma = options.gamma ?? 1.1 * 2 * (1 + 1 / d) ** (1 / d) * (volume / unitBall(d)) ** (1 / d)
  if (!(Number.isInteger(maxSamples) && maxSamples >= 0)) {
    throw new OmaiError('value', `${name}: maxSamples ${maxSamples} must be a non-negative integer`)
  }
  if (!(stepSize > 0)) throw new OmaiError('value', `${name}: stepSize ${stepSize} must be positive`)
  if (!(goalBias >= 0 && goalBias <= 1)) {
    throw new OmaiError('value', `${name}: goalBias ${goalBias} must be in [0, 1]`)
  }
  if (!(gamma > 0)) throw new OmaiError('value', `${name}: gamma ${gamma} must be positive`)
  if (!(problem.free(problem.start) && problem.free(problem.goal))) {
    throw new OmaiError('value', `${name}: the start and the goal must be free`)
  }
  return { maxSamples, stepSize, goalBias, gamma }
}

const equal = (a: readonly number[], b: readonly number[]): boolean => a.every((x, i) => x === b[i])

/** Add a node under a parent. */
function grow(s: Growing, point: readonly number[], parent: number, cost: number): number {
  const i = s.tree.points.length
  s.tree.points.push(point)
  s.tree.parents.push(parent)
  s.tree.costs.push(cost)
  s.children.push([])
  s.children[parent]?.push(i)
  return i
}

/** Give a node a new parent and shorten every path below it by what was saved. */
function reparent(s: Growing, node: number, parent: number, cost: number): void {
  const old = s.tree.parents[node] ?? -1
  const siblings = s.children[old]
  siblings?.splice(siblings.indexOf(node), 1)
  s.children[parent]?.push(node)
  s.tree.parents[node] = parent
  const saved = (s.tree.costs[node] ?? 0) - cost
  const stack = [node]
  for (let n = stack.pop(); n !== undefined; n = stack.pop()) {
    s.tree.costs[n] = (s.tree.costs[n] ?? 0) - saved
    stack.push(...(s.children[n] ?? []))
  }
}

/** The path from the root to a node. */
function trace(s: Growing, node: number): (readonly number[])[] {
  const out: (readonly number[])[] = []
  for (let n = node; n >= 0; n = s.tree.parents[n] ?? -1) out.push(s.tree.points[n] ?? [])
  return out.reverse()
}

function treeAlgorithm(problem: MotionProblem, set: Settings, star: boolean): Algorithm<RrtState> {
  const d = problem.lower.length
  const span = problem.upper.map((u, i) => u - (problem.lower[i] ?? 0))
  const radiusAt = (n: number): number => Math.min(set.gamma * (Math.log(n) / n) ** (1 / d), set.stepSize)

  const extend = (s: Growing, sample: readonly number[]): void => {
    let nearest = 0
    let gap = Number.POSITIVE_INFINITY
    for (let i = 0; i < s.tree.points.length; i++) {
      const dist = pointDistance(s.tree.points[i] ?? [], sample)
      if (dist < gap) {
        nearest = i
        gap = dist
      }
    }
    s.nearest = nearest
    const from = s.tree.points[nearest] ?? []
    const reach = Math.min(1, set.stepSize / gap)
    const to = gap <= set.stepSize ? sample : from.map((x, k) => x + reach * ((sample[k] ?? 0) - x))
    // A sample on a node adds nothing.
    if (gap === 0 || !problem.freeSegment(from, to)) {
      s.collisions += 1
      return
    }
    const atGoal = equal(to, problem.goal)
    // The goal is one node: a sample that is the goal once the goal is in the tree adds nothing.
    if (atGoal && s.goalNode >= 0) return
    const radius = star ? radiusAt(s.tree.points.length + 1) : 0
    const near: { readonly node: number; readonly dist: number }[] = []
    if (star) {
      for (let i = 0; i < s.tree.points.length; i++) {
        const dist = pointDistance(s.tree.points[i] ?? [], to)
        if (dist <= radius) near.push({ node: i, dist })
      }
    }
    let parent = nearest
    let cost = (s.tree.costs[nearest] ?? 0) + pointDistance(from, to)
    for (const c of near) {
      const through = (s.tree.costs[c.node] ?? 0) + c.dist
      if (through < cost && problem.freeSegment(s.tree.points[c.node] ?? [], to)) {
        parent = c.node
        cost = through
      }
    }
    const added = grow(s, to, parent, cost)
    s.added = added
    if (atGoal) s.goalNode = added
    for (const c of near) {
      const through = cost + c.dist
      if (c.node !== parent && through < (s.tree.costs[c.node] ?? 0) - 1e-9) {
        if (problem.freeSegment(to, s.tree.points[c.node] ?? [])) {
          reparent(s, c.node, added, through)
          s.rewired.push(c.node)
        }
      }
    }
    const left = pointDistance(to, problem.goal)
    s.goalDistance = Math.min(s.goalDistance, left)
    // A node within one step of the goal tries to reach it.
    if (!atGoal && left <= set.stepSize && problem.freeSegment(to, problem.goal)) {
      if (s.goalNode < 0) {
        s.goalNode = grow(s, problem.goal, added, cost + left)
        s.goalDistance = 0
      } else if (star && cost + left < (s.tree.costs[s.goalNode] ?? 0) - 1e-9) {
        reparent(s, s.goalNode, added, cost + left)
        s.rewired.push(s.goalNode)
      }
    }
  }

  const algorithm: Algorithm<Growing> = {
    name: star ? 'rrt-star' : 'rrt',
    config: {
      maxSamples: set.maxSamples,
      stepSize: set.stepSize,
      goalBias: set.goalBias,
      ...(star ? { gamma: set.gamma } : {}),
    },
    schema: star ? RRT_STAR_SCHEMA : RRT_SCHEMA,
    init: () => {
      const atGoal = equal(problem.start, problem.goal)
      return {
        tree: { points: [problem.start], parents: [-1], costs: [0] },
        children: [[]],
        samples: 0,
        collisions: 0,
        goalDistance: pointDistance(problem.start, problem.goal),
        goalNode: atGoal ? 0 : -1,
        path: atGoal ? [problem.start] : [],
        cost: atGoal ? 0 : Number.POSITIVE_INFINITY,
        sample: null,
        nearest: -1,
        added: -1,
        rewired: [],
        improved: false,
      }
    },
    step: (s, ctx) => {
      const draw = new Generator(ctx.key).uniform([d + 1]).data
      const sample =
        (draw[d] ?? 0) < set.goalBias ? problem.goal : problem.lower.map((l, k) => l + (draw[k] ?? 0) * (span[k] ?? 0))
      s.samples += 1
      s.sample = sample
      s.added = -1
      s.rewired = []
      s.improved = false
      extend(s, sample)
      if (s.goalNode >= 0) {
        const cost = s.tree.costs[s.goalNode] ?? Number.POSITIVE_INFINITY
        if (cost < s.cost - 1e-9) {
          s.cost = cost
          s.path = trace(s, s.goalNode)
          s.improved = true
        }
      }
      return s
    },
    done: (s) => {
      // RRT's own stop test is the goal test (as for depth-first and greedy search): it ends converged on the first
      // path, which is feasible but not the shortest, and the reason says so. RRT* is anytime and draws all its samples.
      if (!star && s.goalNode >= 0) return 'converged'
      if (s.samples < set.maxSamples) return undefined
      // All the samples drawn is a budget spent, with a path or not: the reason says which.
      return 'completed'
    },
    reason: (s, _t, status) => {
      if (status === 'converged') return 'the tree reached the goal: the path is the first one found, not the shortest'
      if (status !== 'completed' || s.samples < set.maxSamples) return undefined
      return s.goalNode >= 0 ? `all ${set.maxSamples} samples drawn` : `no path within ${set.maxSamples} samples`
    },
    observe,
    snapshot: (s) => ({
      ...s,
      tree: { points: [...s.tree.points], parents: [...s.tree.parents], costs: [...s.tree.costs] },
      children: s.children.map((c) => [...c]),
      rewired: [...s.rewired],
    }),
  }
  return algorithm as Algorithm<RrtState>
}

/** The outcome of {@link rrt} and {@link rrtStar}. */
export interface RrtResult extends MotionPlanResult {
  readonly tree: MotionTree
}

function run(algorithm: Algorithm<RrtState>, maxSamples: number, options: RrtStarOptions): RrtResult {
  const { maxSamples: _m, stepSize: _s, goalBias: _b, gamma: _g, ...rest } = options
  const { state } = runAlgorithm(algorithm, { ...rest, maxSteps: maxSamples + 1 })
  return {
    status: state.goalNode >= 0 ? 'solved' : 'failure',
    path: state.path,
    cost: state.cost,
    samples: state.samples,
    nodes: state.tree.points.length,
    collisions: state.collisions,
    tree: state.tree,
  }
}

/**
 * RRT as a traced algorithm: one sample per step, until the tree reaches the goal or the samples run out. Probably
 * complete (it finds a path, when one exists, with probability approaching 1) but not optimal: its paths zig-zag, and
 * more samples do not shorten them.
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, step size and goal bias.
 * @returns The algorithm; its state holds the tree and, once reached, the path.
 * @throws OmaiError with code `value` for bad options or a start or goal that is not free.
 * @concept motion-planning
 * @index algorithm Rapidly exploring random tree, one sample per step.
 * @reference LaValle (1998), Rapidly-exploring random trees: a new tool for path planning.
 * @example
 * ```ts
 * import { motionMaps, rrtAlgorithm } from 'omai-engine/search'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const { state, status } = runAlgorithm(rrtAlgorithm(motionMaps.gap()), { maxSteps: 5001, seed: 0 })
 * ;[status, state.path[0], state.path.at(-1)] // => ['converged', [10, 50], [90, 50]]
 * ```
 */
export function rrtAlgorithm(problem: MotionProblem, options: RrtOptions = {}): Algorithm<RrtState, keyof RrtChannels> {
  return treeAlgorithm(problem, settings(problem, options, 'rrt'), false)
}

/**
 * RRT*: RRT that chooses the best parent for each new node and rewires the nodes near it, so the path converges to the
 * shortest one. It draws all its samples; the best path only shortens.
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, step size, goal bias and rewiring constant.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for bad options or a start or goal that is not free.
 * @concept motion-planning
 * @index algorithm RRT*: rewiring shortens the path towards the optimum.
 * @reference Karaman and Frazzoli (2011), Sampling-based algorithms for optimal motion planning.
 * @example
 * ```ts
 * import { motionMaps, rrtStarAlgorithm } from 'omai-engine/search'
 * rrtStarAlgorithm(motionMaps.gap()).name // => 'rrt-star'
 * ```
 */
export function rrtStarAlgorithm(
  problem: MotionProblem,
  options: RrtStarOptions = {},
): Algorithm<RrtState, keyof RrtStarChannels> {
  return treeAlgorithm(problem, settings(problem, options, 'rrtStar'), true)
}

/**
 * Plan a path with a rapidly exploring random tree (see {@link rrtAlgorithm}).
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, step size, goal bias, seed and tracing.
 * @returns The path, its length, the effort and the tree.
 * @concept motion-planning
 * @index function Plan a path in continuous space with RRT.
 * @example
 * ```ts
 * import { motionMaps, rrt } from 'omai-engine/search'
 * const found = rrt(motionMaps.gap(), { seed: 0 })
 * ;[found.status, found.cost > 80] // => ['solved', true]
 * ```
 */
export function rrt(problem: MotionProblem, options: RrtOptions = {}): RrtResult {
  return run(rrtAlgorithm(problem, options), options.maxSamples ?? 5000, options)
}

/**
 * Plan a short path with RRT* (see {@link rrtStarAlgorithm}).
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, step size, goal bias, rewiring constant, seed and tracing.
 * @returns The best path, its length, the effort and the tree.
 * @concept motion-planning
 * @index function Plan a near-shortest path with RRT*.
 * @example
 * ```ts
 * import { motionMaps, rrtStar } from 'omai-engine/search'
 * const found = rrtStar(motionMaps.open(), { maxSamples: 2000, seed: 0 })
 * // The shortest path across the open map is 80 long, and the found one is near it.
 * ;[found.status, found.cost >= 80, found.cost < 83] // => ['solved', true, true]
 * ```
 */
export function rrtStar(problem: MotionProblem, options: RrtStarOptions = {}): RrtResult {
  return run(rrtStarAlgorithm(problem, options), options.maxSamples ?? 5000, options)
}
