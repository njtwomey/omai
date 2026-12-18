/**
 * Visit counts of random walks from a node, and the importance neighbourhood PinSage builds from them: the nodes the
 * walks visit most, weighted by their share of the visits. With restarts the shares estimate personalised PageRank. The
 * counting is a stepped algorithm, one walk a step, so the estimate can be watched settling.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  abs,
  add,
  arange,
  argsort,
  asTensor,
  bincount,
  cast,
  div,
  equal,
  greater,
  item,
  mul,
  slice,
  sub,
  sum,
  type Tensor,
  take,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { type Graph, type NodeId, nodeIndex } from './graph.ts'
import { randomWalks } from './sampling.ts'

/** Options of the walk counts. */
export interface WalkVisitOptions {
  /** The number of walks (default 200). */
  readonly walks?: number
  /** The steps of each walk (default 10). */
  readonly length?: number
  /** The probability of jumping back to the start at each step (default 0). */
  readonly restart?: number
  /** Choose steps in proportion to edge weights (default false). */
  readonly weighted?: boolean
  /** The random key. */
  readonly key: Key
}

/** The state of {@link walkVisitAlgorithm}. */
export interface WalkVisitState {
  /** Walks made. */
  readonly t: number
  /** How often each node has been visited `[n]`, starts included. */
  readonly counts: Tensor
  /** The total variation between the shares of visits before and after the last walk. */
  readonly change: number
}

/** What {@link walkVisitAlgorithm} records at every step. */
export interface WalkVisitChannels {
  readonly visits: CountSteps
  readonly change: RealSteps
  readonly counts: TensorSteps
}

/** The channels of {@link walkVisitAlgorithm}, for `observedRun`. */
export const walkVisitChannels: ChannelTable<WalkVisitChannels> = {
  visits: stepChannels.integer('the visits counted so far'),
  change: stepChannels.real('the total variation the last walk made to the shares of visits', 'lower'),
  counts: stepChannels.float64('how often each node has been visited', 'nodes'),
}

/**
 * Count the visits of random walks from one node, as a stepped {@link Algorithm}: each step is one more walk.
 *
 * @param g - The graph.
 * @param start - The node the walks start from.
 * @param options - walks, length, restart, weighted and the key.
 * @returns The algorithm; the state's `counts` are the visits of each node.
 * @throws OmaiError with code `value` for a node not in the graph or a number of walks that is not positive.
 * @index algorithm Random-walk visit counts from a node, one walk a step.
 * @example
 * ```ts
 * import { pathGraph, walkVisitAlgorithm } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const { state } = runAlgorithm(walkVisitAlgorithm(pathGraph(2), 0, { walks: 3, length: 1, key: key(0) }), {
 *   maxSteps: 10,
 * })
 * toFlat(state.counts) // => [3, 3]
 * ```
 */
export function walkVisitAlgorithm(
  g: Graph,
  start: NodeId,
  options: WalkVisitOptions,
): Algorithm<WalkVisitState, keyof WalkVisitChannels> {
  const walks = options.walks ?? 200
  const length = options.length ?? 10
  const restart = options.restart ?? 0
  if (!(Number.isInteger(walks) && walks >= 1)) throw new OmaiError('value', 'walkVisitCounts: walks must be positive')
  const home = nodeIndex(g, start)
  const n = g.n
  return {
    name: 'walk-visit-counts',
    config: { start: home, walks, length, restart },
    schema: channels({
      metrics: {
        visits: { description: walkVisitChannels.visits.description },
        change: { description: walkVisitChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: { counts: { role: 'state', description: walkVisitChannels.counts.description, shape: ['nodes'] } },
    }),
    init: () => ({ t: 0, counts: zeros([n]) as Tensor, change: 1 }),
    step: (s) => {
      const [path] = randomWalks(g, [home], length, foldIn(options.key, s.t), {
        restart,
        weighted: options.weighted ?? false,
      })
      const counts = add(s.counts, cast(bincount(asTensor(path as number[], 'int32'), n), 'float64')) as Tensor
      const change = s.t === 0 ? 1 : 0.5 * item(sum(abs(sub(div(counts, sum(counts)), div(s.counts, sum(s.counts))))))
      return { t: s.t + 1, counts, change }
    },
    done: (s) => (s.t >= walks ? 'converged' : undefined),
    reason: () => 'every walk is made',
    observe: (s): ObservationOf<WalkVisitChannels> =>
      s.t === 0
        ? {}
        : {
            metrics: { visits: item(sum(s.counts)), change: s.change },
            tensors: { counts: { role: 'state', value: s.counts, shape: [n] } },
          },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as WalkVisitState,
  }
}

/**
 * The visits of `walks` random walks from one node.
 *
 * @param g - The graph.
 * @param start - The node the walks start from.
 * @param options - walks, length, restart, weighted and the key.
 * @returns How often each node was visited `[n]`, starts included.
 * @index function Random-walk visit counts from a node (personalised PageRank with restarts).
 * @example
 * ```ts
 * import { pathGraph, walkVisitCounts } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * walkVisitCounts(pathGraph(3), 1, { walks: 4, length: 2, restart: 1, key: key(0) }) // => [0, 12, 0]
 * ```
 */
export function walkVisitCounts(g: Graph, start: NodeId, options: WalkVisitOptions): Tensor {
  const algorithm = walkVisitAlgorithm(g, start, options)
  return runAlgorithm(algorithm, { maxSteps: options.walks ?? 200 }).state.counts
}

/** The neighbourhood {@link importanceNeighbourhood} returns. */
export interface ImportanceNeighbourhood {
  /** The indices of the most visited nodes, most visited first `[k]`, k at most `T`. */
  readonly nodes: Tensor
  /** Their shares of the visits to these nodes `[k]`, summing to 1. */
  readonly weights: Tensor
  /** The visits of every node `[n]`. */
  readonly counts: Tensor
}

/**
 * PinSage's importance neighbourhood of a node: the `T` nodes other than itself that random walks from it visit most,
 * each weighted by its share of their visits. Ties go to the lower index; nodes never visited are left out.
 *
 * @param g - The graph.
 * @param u - The node.
 * @param options - `T` (default 10) and the options of the walks.
 * @returns The nodes, their weights and all the visit counts.
 * @index function PinSage's importance neighbourhood from random-walk visit counts.
 * @example
 * ```ts
 * import { importanceNeighbourhood, starGraph } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * importanceNeighbourhood(starGraph(3), 1, { T: 1, walks: 20, length: 4, key: key(0) }).nodes // => [0]
 * ```
 */
export function importanceNeighbourhood(
  g: Graph,
  u: NodeId,
  options: WalkVisitOptions & { readonly T?: number },
): ImportanceNeighbourhood {
  const T = options.T ?? 10
  if (!(Number.isInteger(T) && T >= 1)) throw new OmaiError('value', 'importanceNeighbourhood: T must be positive')
  const counts = walkVisitCounts(g, u, options)
  const others = where(equal(arange(g.n), nodeIndex(g, u)), 0, counts) as Tensor
  const k = Math.min(T, item(sum(cast(greater(others, 0), 'float64'))))
  const nodes = slice(argsort(others, 0, true), [0], [k]) as Tensor
  const visits = take(others, nodes, 0) as Tensor
  return { nodes, weights: mul(visits, div(1, k === 0 ? 1 : sum(visits))) as Tensor, counts }
}
