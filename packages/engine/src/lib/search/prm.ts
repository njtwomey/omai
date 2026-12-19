/**
 * Probabilistic roadmaps (Kavraki, Svestka, Latombe and Overmars, 1996): sample free configurations, join each to its
 * nearest neighbours by straight segments that do not collide, and answer the query with a shortest path over the graph
 * that results. Each step of the algorithm takes one sample, so the roadmap is watched growing and the path shortening;
 * the query is A* (`aStarSearch`) with the straight-line distance to the goal.
 */

import { OmaiError } from '../base/index.ts'
import { UnionFind } from '../graph/index.ts'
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
import { aStarSearch } from './informed.ts'
import { type MotionPlanResult, type MotionProblem, pointDistance } from './motion.ts'
import type { SearchRunOptions } from './problem.ts'
import type { FoundRoute } from './rrt.ts'

/** Options of {@link prm}. */
export interface PrmOptions extends SearchRunOptions {
  /** The samples drawn (default 500). */
  readonly maxSamples?: number
  /** The nearest nodes each new one tries to join (default 10). */
  readonly neighbours?: number
  /** Stop as soon as the start and the goal are connected, instead of drawing every sample (default false). */
  readonly stopWhenConnected?: boolean
}

/** A roadmap: free configurations and the pairs of them joined by free segments. Node 0 is the start, node 1 the goal. */
export interface Roadmap {
  readonly points: readonly (readonly number[])[]
  readonly edges: readonly (readonly [number, number])[]
}

/** The state of {@link prmAlgorithm}. */
export interface PrmState {
  readonly roadmap: Roadmap
  readonly samples: number
  /** Samples that were not free. */
  readonly collisions: number
  /** Connected components of the roadmap. */
  readonly components: number
  /** Whether the start and the goal are in one component. */
  readonly connected: boolean
  readonly path: readonly (readonly number[])[]
  readonly cost: number
  /** Nodes the last query expanded. */
  readonly expanded: number
  /** The last sample and the node it became (-1 when it was not free). */
  readonly sample: readonly number[] | null
  readonly added: number
  /** The nodes the last one was joined to. */
  readonly joined: readonly number[]
  /** Whether the last step found a path or shortened it. */
  readonly improved: boolean
}

interface Building {
  roadmap: { points: (readonly number[])[]; edges: [number, number][] }
  readonly adjacency: { readonly to: number; readonly length: number }[][]
  readonly joins: UnionFind
  samples: number
  collisions: number
  components: number
  connected: boolean
  path: (readonly number[])[]
  cost: number
  expanded: number
  sample: readonly number[] | null
  added: number
  joined: number[]
  improved: boolean
}

/** One record of the `roadmap` channel: a sample, the node it became and the nodes it was joined to. */
export type RoadmapGrowth = {
  readonly sample: readonly number[]
  readonly node: number | null
  readonly joined: readonly number[]
}

/** What {@link prmAlgorithm} writes. */
export interface PrmChannels {
  readonly nodes: CountSteps
  readonly edges: CountSteps
  readonly components: CountSteps
  readonly collisions: CountSteps
  readonly pathCost: RealSteps
  readonly expanded: CountSteps
  readonly roadmap: Stepped<readonly RoadmapGrowth[]>
  readonly solution: Stepped<readonly FoundRoute[]>
}

const points = valueTypes.list(valueTypes.real())

/**
 * The channels of {@link prmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { prmChannels } from 'omai-engine/search'
 * Object.keys(prmChannels).length // => 8
 * ```
 */
export const prmChannels: ChannelTable<PrmChannels> = {
  nodes: stepChannels.integer('nodes of the roadmap'),
  edges: stepChannels.integer('edges of the roadmap'),
  components: stepChannels.integer('connected components of the roadmap'),
  collisions: stepChannels.integer('samples that were not free'),
  pathCost: stepChannels.real('length of the best path over the roadmap', 'lower'),
  expanded: stepChannels.integer('nodes the query expanded'),
  roadmap: stepChannel(
    'the sample of the step, the node it became and the nodes it was joined to',
    valueTypes.record({
      sample: points,
      node: valueTypes.nullable(valueTypes.integer()),
      joined: valueTypes.list(valueTypes.integer()),
    }),
  ),
  solution: stepChannel(
    'a path from start to goal, when found or shortened',
    valueTypes.record({ path: valueTypes.list(points), cost: valueTypes.real() }),
  ),
}

const PRM_SCHEMA: TraceSchema = channels({
  metrics: {
    nodes: { description: 'nodes of the roadmap' },
    edges: { description: 'edges of the roadmap' },
    components: { description: 'connected components of the roadmap', direction: 'lower' },
    collisions: { description: 'samples that were not free' },
    pathCost: { description: 'length of the best path over the roadmap', quantity: 'objective', direction: 'lower' },
    expanded: { description: 'nodes the query expanded' },
  },
  messages: {
    roadmap: {
      description: 'the sample of the step, the node it became and the nodes it was joined to',
      payload: { sample: 'configuration drawn', node: 'node added, or null', joined: 'nodes joined to it' },
    },
    solution: { description: 'a path from start to goal', payload: { path: 'configurations', cost: 'length' } },
  },
})

function observe(s: PrmState): ObservationOf<PrmChannels> {
  const messages: ObservedMessage<PrmChannels>[] = []
  if (s.sample !== null) {
    messages.push({
      kind: 'roadmap',
      payload: { sample: s.sample, node: s.added < 0 ? null : s.added, joined: s.joined },
    })
  }
  if (s.improved) messages.push({ kind: 'solution', payload: { path: s.path, cost: s.cost } })
  return {
    metrics: {
      nodes: s.roadmap.points.length,
      edges: s.roadmap.edges.length,
      components: s.components,
      collisions: s.collisions,
      // There is no path, and no query, until the start and the goal are connected.
      ...(s.connected ? { pathCost: s.cost, expanded: s.expanded } : {}),
    },
    messages,
  }
}

/**
 * A probabilistic roadmap as a traced algorithm: one sample per step, joined to its nearest neighbours; once the start
 * and the goal are connected the shortest path over the roadmap is kept up to date. Probably complete, and its paths
 * shorten as the roadmap fills.
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, the neighbours tried and whether to stop at the first path.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for bad options or a start or goal that is not free.
 * @concept motion-planning
 * @index algorithm Probabilistic roadmap, one sample per step.
 * @reference Kavraki et al. (1996), Probabilistic roadmaps for path planning in high-dimensional configuration spaces.
 * @example
 * ```ts
 * import { motionMaps, prmAlgorithm } from 'omai-engine/search'
 * prmAlgorithm(motionMaps.gap()).name // => 'prm'
 * ```
 */
export function prmAlgorithm(problem: MotionProblem, options: PrmOptions = {}): Algorithm<PrmState, keyof PrmChannels> {
  const maxSamples = options.maxSamples ?? 500
  const k = options.neighbours ?? 10
  const stopWhenConnected = options.stopWhenConnected ?? false
  if (!(Number.isInteger(maxSamples) && maxSamples >= 0)) {
    throw new OmaiError('value', `prm: maxSamples ${maxSamples} must be a non-negative integer`)
  }
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', `prm: neighbours ${k} must be a positive integer`)
  if (!(problem.free(problem.start) && problem.free(problem.goal))) {
    throw new OmaiError('value', 'prm: the start and the goal must be free')
  }
  const d = problem.lower.length
  const span = problem.upper.map((u, i) => u - (problem.lower[i] ?? 0))

  /** Add a node and join it to those of its `k` nearest that a free segment reaches. */
  const insert = (s: Building, point: readonly number[]): void => {
    const nearest = s.roadmap.points
      .map((p, i) => ({ node: i, length: pointDistance(p, point) }))
      .sort((a, b) => a.length - b.length || a.node - b.node)
      .slice(0, k)
    const node = s.roadmap.points.length
    s.roadmap.points.push(point)
    s.adjacency.push([])
    s.components += 1
    s.added = node
    for (const { node: other, length } of nearest) {
      if (!problem.freeSegment(s.roadmap.points[other] ?? [], point)) continue
      s.roadmap.edges.push([other, node])
      s.adjacency[other]?.push({ to: node, length })
      s.adjacency[node]?.push({ to: other, length })
      s.joined.push(other)
      if (s.joins.union(other, node)) s.components -= 1
    }
  }

  /** The shortest path from the start to the goal over the roadmap, kept when it is shorter than the last. */
  const query = (s: Building): void => {
    const at = (i: number): readonly number[] => s.roadmap.points[i] ?? []
    const length = (i: number, j: number): number => pointDistance(at(i), at(j))
    const found = aStarSearch<number, number>({
      initial: 0,
      actions: (i) => (s.adjacency[i] ?? []).map((e) => e.to),
      result: (_i, to) => to,
      isGoal: (i) => i === 1,
      stepCost: (i, _to, j) => length(i, j),
      heuristic: (i) => length(i, 1),
      key: (i) => i,
    })
    s.expanded = found.stats.expanded
    if (found.cost < s.cost - 1e-9) {
      s.cost = found.cost
      s.path = found.path.map(at)
      s.improved = true
    }
  }

  const algorithm: Algorithm<Building> = {
    name: 'prm',
    config: { maxSamples, neighbours: k, stopWhenConnected },
    schema: PRM_SCHEMA,
    init: () => {
      const s: Building = {
        roadmap: { points: [], edges: [] },
        adjacency: [],
        joins: new UnionFind(maxSamples + 2),
        samples: 0,
        collisions: 0,
        components: 0,
        connected: false,
        path: [],
        cost: Number.POSITIVE_INFINITY,
        expanded: 0,
        sample: null,
        added: -1,
        joined: [],
        improved: false,
      }
      insert(s, problem.start)
      insert(s, problem.goal)
      s.connected = s.joins.connected(0, 1)
      if (s.connected) query(s)
      // The first step is the first sample: what init joined is not the work of a step.
      return { ...s, added: -1, joined: [], improved: false }
    },
    step: (s, ctx) => {
      const draw = new Generator(ctx.key).uniform([d]).data
      const sample = problem.lower.map((l, i) => l + (draw[i] ?? 0) * (span[i] ?? 0))
      s.samples += 1
      s.sample = sample
      s.added = -1
      s.joined = []
      s.improved = false
      if (!problem.free(sample)) {
        s.collisions += 1
        return s
      }
      insert(s, sample)
      s.connected = s.joins.connected(0, 1)
      if (s.connected && s.joined.length > 0) query(s)
      return s
    },
    done: (s) => {
      if (stopWhenConnected && s.connected) return 'converged'
      if (s.samples < maxSamples) return undefined
      // All the samples drawn is a budget spent, connected or not: the reason says which.
      return 'completed'
    },
    reason: (s, _t, status) => {
      if (status === 'converged') return 'the start and the goal are connected'
      if (status !== 'completed' || s.samples < maxSamples) return undefined
      return s.connected
        ? `all ${maxSamples} samples drawn`
        : `the start and the goal are not connected after ${maxSamples} samples`
    },
    observe,
    snapshot: (s) => ({
      ...s,
      roadmap: { points: [...s.roadmap.points], edges: [...s.roadmap.edges] },
      adjacency: s.adjacency.map((a) => [...a]),
    }),
  }
  return algorithm as Algorithm<PrmState, keyof PrmChannels>
}

/** The outcome of {@link prm}. */
export interface PrmResult extends MotionPlanResult {
  readonly roadmap: Roadmap
}

/**
 * Plan a path over a probabilistic roadmap (see {@link prmAlgorithm}).
 *
 * @param problem - The motion problem.
 * @param options - The sample budget, neighbours, seed and tracing.
 * @returns The path, its length, the effort and the roadmap.
 * @concept motion-planning
 * @index function Plan a path in continuous space over a probabilistic roadmap.
 * @example
 * ```ts
 * import { motionMaps, prm } from 'omai-engine/search'
 * const found = prm(motionMaps.gap(), { seed: 0 })
 * ;[found.status, found.cost > 80, found.cost < 110] // => ['solved', true, true]
 * ```
 */
export function prm(problem: MotionProblem, options: PrmOptions = {}): PrmResult {
  const { maxSamples = 500, neighbours: _k, stopWhenConnected: _c, ...rest } = options
  const { state } = runAlgorithm(prmAlgorithm(problem, options), { ...rest, maxSteps: maxSamples + 1 })
  return {
    status: state.connected ? 'solved' : 'failure',
    path: state.path,
    cost: state.cost,
    samples: state.samples,
    nodes: state.roadmap.points.length,
    collisions: state.collisions,
    roadmap: state.roadmap,
  }
}
