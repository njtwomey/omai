/**
 * Graph traversal: breadth-first and depth-first search as traced algorithms (BFS by layers with distances and parents,
 * DFS with pre- and postorder and tree, back, forward and cross edge classification), and what follows from them:
 * topological sorting, acyclicity and cycle finding, bipartite colouring and k-hop neighbourhoods.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { dict, knobOption, type OptionTable, optionTable } from '../space/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  type ObservationOf,
  runAlgorithm,
  type Stepped,
  scalar,
  stepChannel,
  stepChannels,
  type TensorSteps,
  tensor,
  valueTypes,
} from '../trace/index.ts'
import { loggedSchema, runFields } from './_run.ts'
import type { Adjacency, Graph, GraphRunOptions, NodeId } from './graph.ts'
import { nodeIndex } from './graph.ts'
import { IndexedQueue } from './structures.ts'

/** Which edges a traversal follows in a directed graph: out-edges (default), in-edges, or both. */
export type EdgeDirection = 'out' | 'in' | 'both'

function sides(g: Graph, direction: EdgeDirection): readonly Adjacency[] {
  if (!g.directed || direction === 'out') return [g.out]
  return direction === 'in' ? [g.in] : [g.out, g.in]
}

/**
 * The state of a breadth-first search: one layer per step. A step records the layer in the arrays below instead of
 * copying them, so the states of one run share `distance`, `parent`, `order` and `layers`: keep a `snapshot` of a
 * state you want to look at later.
 */
export interface BfsState {
  /** Hops from the nearest source (-1 when not reached). */
  readonly distance: Int32Array
  /** The node each was discovered from (-1 for sources and unreached nodes). */
  readonly parent: Int32Array
  /** Nodes in discovery order. */
  readonly order: readonly number[]
  /** The nodes discovered last (the next layer to expand). */
  readonly frontier: readonly number[]
  readonly layers: readonly (readonly number[])[]
}

/** The start nodes (distinct, in order), the adjacencies to follow and the depth limit of a breadth-first search. */
function bfsSetup(
  g: Graph,
  sources: NodeId | readonly NodeId[],
  options: { readonly direction?: EdgeDirection; readonly maxDepth?: number },
): { starts: number[]; adj: readonly Adjacency[]; maxDepth: number } {
  const starts = [...new Set((Array.isArray(sources) ? sources : [sources]).map((v: NodeId) => nodeIndex(g, v)))]
  return {
    starts,
    adj: sides(g, options.direction ?? 'out'),
    maxDepth: options.maxDepth ?? Number.POSITIVE_INFINITY,
  }
}

/**
 * Expand one layer: the undiscovered neighbours of `frontier`, in discovery order, with their distance and parent
 * written into `distance` and `parent` (which the caller owns).
 */
function expandLayer(
  adj: readonly Adjacency[],
  frontier: readonly number[],
  distance: Int32Array,
  parent: Int32Array,
): number[] {
  const next: number[] = []
  for (let i = 0; i < frontier.length; i++) {
    const u = frontier[i] ?? 0
    for (const a of adj) {
      for (let k = a.indptr[u] ?? 0; k < (a.indptr[u + 1] ?? 0); k++) {
        const v = a.indices[k] ?? 0
        if (distance[v] !== -1) continue
        distance[v] = (distance[u] ?? 0) + 1
        parent[v] = u
        next.push(v)
      }
    }
  }
  return next
}

/** The result of {@link bfs}. */
export interface BfsResult {
  readonly order: readonly number[]
  readonly distance: Int32Array
  readonly parent: Int32Array
  readonly layers: readonly (readonly number[])[]
}

/** One layer of a breadth-first search, as its `layer` channel holds it. */
export type BfsLayer = {
  /** Hops from the sources. */
  readonly depth: number
  readonly nodes: readonly number[]
}

/** What {@link bfsAlgorithm} writes. */
export interface BfsChannels {
  readonly visited: CountSteps
  readonly frontier: CountSteps
  readonly layer: Stepped<readonly BfsLayer[]>
}

/**
 * The channels of breadth-first search, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bfsAlgorithm, bfsChannels, pathGraph } from 'omai-engine/graph'
 * import { observedRun } from 'omai-engine/trace'
 * const out = observedRun(bfsAlgorithm(pathGraph(3), 0), bfsChannels, { layer: true }, { maxSteps: 10 })
 * out.observed.layer.values.map((l) => l.nodes) // => [[0], [1], [2], []]
 * ```
 */
export const bfsChannels: ChannelTable<BfsChannels> = {
  visited: stepChannels.integer('nodes discovered so far'),
  frontier: stepChannels.integer('size of the newest layer'),
  layer: stepChannel(
    'the newest layer',
    valueTypes.record({
      depth: valueTypes.integer('hops'),
      nodes: valueTypes.list(valueTypes.integer(), 'node indices'),
    }),
  ),
}

/**
 * Breadth-first search as a traced algorithm: each step expands one layer, discovering neighbours in adjacency order
 * (ascending index), so the order matches scipy's `breadth_first_order`.
 *
 * @param g - The graph.
 * @param sources - The start node or nodes.
 * @param options - Which edges to follow in a directed graph, and a depth limit.
 * @returns The algorithm.
 * @concept graph-traversal
 * @index algorithm Breadth-first search as a traced algorithm.
 * @example
 * ```ts
 * import { bfsAlgorithm, pathGraph } from 'omai-engine/graph'
 * bfsAlgorithm(pathGraph(3), 0).name // => 'bfs'
 * ```
 */
export function bfsAlgorithm(
  g: Graph,
  sources: NodeId | readonly NodeId[],
  options: { readonly direction?: EdgeDirection; readonly maxDepth?: number } = {},
): Algorithm<BfsState, keyof BfsChannels> {
  const { starts, adj, maxDepth } = bfsSetup(g, sources, options)
  return {
    name: 'bfs',
    config: { sources: starts, direction: options.direction ?? 'out' } as Json,
    schema: channels({
      metrics: {
        visited: { description: bfsChannels.visited.description },
        frontier: { description: bfsChannels.frontier.description },
      },
      messages: {
        layer: { description: bfsChannels.layer.description, payload: { depth: 'hops', nodes: 'node indices' } },
      },
    }),
    init: () => {
      const distance = new Int32Array(g.n).fill(-1)
      const parent = new Int32Array(g.n).fill(-1)
      for (const s of starts) distance[s] = 0
      const first = [...starts]
      return { distance, parent, order: [...starts], frontier: first, layers: [first] }
    },
    step: (s) => {
      // The arrays are the run's own: a layer adds to them in place and the new state shares them.
      const { distance, parent, order, layers } = s as BfsState & { order: number[]; layers: (readonly number[])[] }
      const next = expandLayer(adj, s.frontier, distance, parent)
      for (const v of next) order.push(v)
      layers.push(next)
      return { distance, parent, order, frontier: next, layers }
    },
    snapshot: (s) => ({
      distance: Int32Array.from(s.distance),
      parent: Int32Array.from(s.parent),
      order: [...s.order],
      frontier: s.frontier,
      layers: [...s.layers],
    }),
    done: (s) => (s.frontier.length === 0 || s.layers.length - 1 >= maxDepth ? 'completed' : undefined),
    reason: (s, _t, status) =>
      status === 'completed'
        ? s.frontier.length === 0
          ? 'every node in reach is visited'
          : `the depth limit ${maxDepth} is reached`
        : undefined,
    observe: (s): ObservationOf<BfsChannels> => ({
      metrics: { visited: s.order.length, frontier: s.frontier.length },
      messages: [{ kind: 'layer', payload: { depth: s.layers.length - 1, nodes: [...s.frontier] } }],
    }),
  }
}

/**
 * Breadth-first search (scipy.sparse.csgraph.breadth_first_order, NetworkX bfs_layers): discovery order, hop
 * distances, the BFS tree as parents, and the layers.
 *
 * @param g - The graph.
 * @param sources - The start node or nodes.
 * @param options - Edge direction, a depth limit, and tracing.
 * @returns Order, distances (-1 when unreached), parents (-1 for roots and unreached nodes) and layers.
 * @concept graph-traversal
 * @index function Breadth-first search, also available as a traced algorithm.
 * @example
 * ```ts
 * import { bfs, graph } from 'omai-engine/graph'
 * const r = bfs(graph([[0, 1], [0, 2], [1, 3], [2, 3]]), 0)
 * r.order // => [0, 1, 2, 3]
 * Array.from(r.distance) // => [0, 1, 1, 2]
 * r.layers // => [[0], [1, 2], [3]]
 * ```
 */
export function bfs(
  g: Graph,
  sources: NodeId | readonly NodeId[],
  options: { readonly direction?: EdgeDirection; readonly maxDepth?: number } & GraphRunOptions = {},
): BfsResult {
  const { direction, maxDepth, ...run } = options
  if (Object.values(run).every((v) => v === undefined)) {
    // Nothing records the run, so the layers are expanded by the same kernel without the stepper (the steps are equal).
    const { starts, adj, maxDepth: limit } = bfsSetup(g, sources, options)
    const distance = new Int32Array(g.n).fill(-1)
    const parent = new Int32Array(g.n).fill(-1)
    for (const s of starts) distance[s] = 0
    const order = [...starts]
    const layers: (readonly number[])[] = [[...starts]]
    for (let frontier = layers[0] ?? []; frontier.length > 0 && layers.length - 1 < limit; ) {
      frontier = expandLayer(adj, frontier, distance, parent)
      for (const v of frontier) order.push(v)
      layers.push(frontier)
    }
    return { order, distance, parent, layers: layers.filter((l) => l.length > 0) }
  }
  const algorithm = bfsAlgorithm(g, sources, {
    ...(direction === undefined ? {} : { direction }),
    ...(maxDepth === undefined ? {} : { maxDepth }),
  })
  const { state } = runAlgorithm(algorithm, { ...run, maxSteps: g.n + 1 })
  const layers = state.layers.filter((l) => l.length > 0)
  return { order: state.order, distance: state.distance, parent: state.parent, layers }
}

/** The kind of an edge in a depth-first search: tree, back (to an ancestor), forward (to a descendant) or cross. */
export type DfsEdgeKind = 'tree' | 'back' | 'forward' | 'cross'

/** An edge examined by a depth-first search, with its classification. */
export interface DfsEdge {
  readonly source: number
  readonly target: number
  readonly kind: DfsEdgeKind
}

/**
 * The state of a depth-first search: the explicit stack and the times so far. Steps update the arrays in place (the
 * search only ever adds to them), so keep a copy of a state you want to look at later.
 */
export interface DfsState {
  /** Stack frames: a node and the position of its next adjacency entry. */
  readonly stack: [number, number][]
  /** 0 white (unseen), 1 grey (on the stack), 2 black (finished). */
  readonly colour: Uint8Array
  readonly discovery: Int32Array
  readonly finish: Int32Array
  readonly parent: Int32Array
  readonly preorder: number[]
  readonly postorder: number[]
  readonly edges: DfsEdge[]
  /** Undirected graphs: whether a node has skipped the edge back to its parent. */
  readonly skipped: Uint8Array
  /** The next candidate root. */
  readonly nextRoot: number
  readonly time: number
  /** What the last step did. */
  readonly event?: DfsStepEvent
}

/** What one step of a depth-first search did: it discovered or finished a node, or examined an edge. */
export type DfsStepEvent = {
  readonly kind: DfsEdgeKind | 'discover' | 'finish'
  readonly source: number
  readonly target: number
}

/** What {@link dfsAlgorithm} writes. */
export interface DfsChannels {
  readonly visited: CountSteps
  readonly depth: CountSteps
  readonly event: Stepped<readonly DfsStepEvent[]>
}

/**
 * The channels of depth-first search, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dfsAlgorithm, dfsChannels, pathGraph } from 'omai-engine/graph'
 * import { observedRun } from 'omai-engine/trace'
 * const out = observedRun(dfsAlgorithm(pathGraph(2)), dfsChannels, { event: true }, { maxSteps: 9 })
 * out.observed.event.values.map((e) => e.kind) // => ['discover', 'tree', 'finish', 'finish']
 * ```
 */
export const dfsChannels: ChannelTable<DfsChannels> = {
  visited: stepChannels.integer('nodes discovered so far'),
  depth: stepChannels.integer('stack depth'),
  event: stepChannel(
    'what the step did',
    valueTypes.record({
      kind: valueTypes.text('event'),
      source: valueTypes.integer('node'),
      target: valueTypes.integer('node'),
    }),
  ),
}

/** The result of {@link dfs}. */
export interface DfsResult {
  readonly preorder: readonly number[]
  readonly postorder: readonly number[]
  readonly parent: Int32Array
  /** Discovery and finish times (-1 when unreached), counting both events on one clock. */
  readonly discovery: Int32Array
  readonly finish: Int32Array
  /** Every examined edge, classified, in the order examined (each undirected edge once). */
  readonly edges: readonly DfsEdge[]
}

/**
 * Depth-first search as a traced algorithm: each step discovers a node, examines one edge or finishes a node.
 * Neighbours are visited in ascending index order. Edges are classified as tree, back, forward or cross (undirected
 * graphs have only tree and back edges, and each edge is reported once, from the side that examines it first).
 *
 * @param g - The graph.
 * @param source - The start node; omitted, every node is a root in index order (a depth-first forest).
 * @returns The algorithm.
 * @concept graph-traversal
 * @index algorithm Depth-first search.
 * @example
 * ```ts
 * import { dfsAlgorithm, pathGraph } from 'omai-engine/graph'
 * dfsAlgorithm(pathGraph(3)).name // => 'dfs'
 * ```
 */
export function dfsAlgorithm(g: Graph, source?: NodeId): Algorithm<DfsState, keyof DfsChannels> {
  const only = source === undefined ? undefined : nodeIndex(g, source)
  const a = g.out
  const pushNode = (s: DfsState, v: number, from: number, time: number): number => {
    s.colour[v] = 1
    s.discovery[v] = time
    s.parent[v] = from
    s.preorder.push(v)
    s.stack.push([v, a.indptr[v] ?? 0])
    return time + 1
  }
  return {
    name: 'dfs',
    config: { source: only ?? null } as Json,
    schema: channels({
      metrics: {
        visited: { description: dfsChannels.visited.description },
        depth: { description: dfsChannels.depth.description },
      },
      messages: {
        event: {
          description: dfsChannels.event.description,
          payload: { kind: 'event', source: 'node', target: 'node' },
        },
      },
    }),
    init: () => ({
      stack: [],
      colour: new Uint8Array(g.n),
      discovery: new Int32Array(g.n).fill(-1),
      finish: new Int32Array(g.n).fill(-1),
      parent: new Int32Array(g.n).fill(-1),
      preorder: [],
      postorder: [],
      edges: [],
      skipped: new Uint8Array(g.n),
      nextRoot: only ?? 0,
      time: 0,
    }),
    step: (s) => {
      for (;;) {
        const top = s.stack[s.stack.length - 1]
        if (top === undefined) {
          let r = s.nextRoot
          while (r < g.n && s.colour[r] !== 0) r++
          const time = pushNode(s, r, -1, s.time)
          return { ...s, nextRoot: r + 1, time, event: { kind: 'discover', source: r, target: r } }
        }
        const [u, k] = top
        if (k >= (a.indptr[u + 1] ?? 0)) {
          s.stack.pop()
          s.colour[u] = 2
          s.finish[u] = s.time
          s.postorder.push(u)
          return { ...s, time: s.time + 1, event: { kind: 'finish', source: u, target: u } }
        }
        top[1] = k + 1
        const v = a.indices[k] ?? 0
        const c = s.colour[v] ?? 0
        // An undirected graph skips the reverse of the tree edge it came in on (once: there are no parallel edges).
        if (!g.directed && v === s.parent[u] && s.skipped[u] === 0) {
          s.skipped[u] = 1
          continue
        }
        if (c === 0) {
          s.edges.push({ source: u, target: v, kind: 'tree' })
          const time = pushNode(s, v, u, s.time)
          return { ...s, time, event: { kind: 'tree', source: u, target: v } }
        }
        // A finished neighbour in an undirected graph: the edge was reported from its other end.
        if (c === 2 && !g.directed) continue
        const kind: DfsEdgeKind = c === 1 ? 'back' : (s.discovery[u] ?? 0) < (s.discovery[v] ?? 0) ? 'forward' : 'cross'
        s.edges.push({ source: u, target: v, kind })
        return { ...s, event: { kind, source: u, target: v } }
      }
    },
    done: (s) => {
      if (s.stack.length > 0) return undefined
      if (only !== undefined) return s.preorder.length > 0 ? 'completed' : undefined
      let r = s.nextRoot
      while (r < g.n && s.colour[r] !== 0) r++
      return r >= g.n ? 'completed' : undefined
    },
    reason: (_s, _t, status) => (status === 'completed' ? 'every node to be searched is visited' : undefined),
    observe: (s): ObservationOf<DfsChannels> => ({
      metrics: { visited: s.preorder.length, depth: s.stack.length },
      messages: s.event === undefined ? [] : [{ kind: 'event', payload: { ...s.event } }],
    }),
  }
}

/**
 * Depth-first search with edge classification (NetworkX dfs_preorder_nodes, dfs_postorder_nodes and
 * dfs_labeled_edges; scipy's depth_first_order): pre- and postorder, the DFS forest as parents, discovery and finish
 * times, and every examined edge classified.
 *
 * @param g - The graph.
 * @param source - The start node; omitted, a depth-first forest over all nodes in index order.
 * @param options - Tracing.
 * @returns Orders, parents, times and classified edges.
 * @concept graph-traversal
 * @example
 * ```ts
 * import { dfs, digraph } from 'omai-engine/graph'
 * const r = dfs(digraph([[0, 1], [1, 2], [2, 0], [0, 2]]), 0)
 * r.preorder // => [0, 1, 2]
 * r.postorder // => [2, 1, 0]
 * r.edges.map((e) => e.kind) // => ['tree', 'tree', 'back', 'forward']
 * ```
 */
export function dfs(g: Graph, source?: NodeId, options: GraphRunOptions = {}): DfsResult {
  const { state } = runAlgorithm(dfsAlgorithm(g, source), { ...options, maxSteps: 3 * (g.n + g.edges.length) + 3 })
  return {
    preorder: state.preorder,
    postorder: state.postorder,
    parent: state.parent,
    discovery: state.discovery,
    finish: state.finish,
    edges: state.edges,
  }
}

/** The paths topological sorting logs, as a type. */
export type OrderPath = 'order/node' | 'order/ready' | 'order/indegree'

/**
 * What topological sorting logs, by path: the node ordered at this step, the nodes ready to be ordered (in the order
 * they will be taken) and the number of unordered predecessors of every node.
 */
export const orderContract: Contract<unknown, OrderPath> = defineContract({
  'order/node': scalar({ description: 'the node placed next in the order at this step' }),
  'order/ready': tensor({
    role: 'state',
    shape: ['ready'],
    description: 'the nodes with no unordered predecessor, in the order they will be taken',
  }),
  'order/indegree': tensor({
    role: 'state',
    shape: ['nodes'],
    description: 'the number of unordered predecessors of each node',
  }),
})

/** How a node waiting to be ordered is prioritised: the key by which the ready queue pops the least first. */
export type ReadyPriority = (node: number, arrival: number) => number

/** What a ready-queue rule can do, for validity rules and selectors. */
export interface ReadyProperties {
  /** Whether the order is unique for a graph (it depends only on node indices, not on arrival). */
  readonly canonical: boolean
}

/**
 * The ready-queue rules of topological sorting as one slot: `smallest` (the smallest ready node first, so the order is
 * unique: NetworkX lexicographical_topological_sort), `largest` (the largest first) and `fifo` (in the order nodes
 * became ready, which is Kahn's original queue).
 *
 * @concept topological-sort
 * @example
 * ```ts
 * import { readyRules } from 'omai-engine/graph'
 * readyRules.names // => ['smallest', 'largest', 'fifo']
 * ```
 */
export const readyRules: OptionTable<ReadyPriority, ReadyProperties> = optionTable(
  {
    smallest: knobOption<ReadyPriority, ReadyProperties>(
      'the smallest ready node first (a unique order)',
      { canonical: true },
      dict({}),
      () => (node) => node,
    ),
    largest: knobOption<ReadyPriority, ReadyProperties>(
      'the largest ready node first (a unique order)',
      { canonical: true },
      dict({}),
      () => (node) => -node,
    ),
    fifo: knobOption<ReadyPriority, ReadyProperties>(
      'in the order the nodes became ready (Kahn)',
      { canonical: false },
      dict({}),
      () => (_node, arrival) => arrival,
    ),
  },
  {
    default: 'smallest',
    label: 'ready rule',
    description: 'Which of the nodes with no unordered predecessor is placed next.',
  },
)

/**
 * The state of {@link topologicalSortAlgorithm}. Steps update the arrays and the queue in place (so a run costs what
 * Kahn's algorithm does); keep a copy of a state you want to look at later.
 */
export interface TopologicalState {
  /** Unordered predecessors of each node. */
  readonly indegree: Int32Array
  /** The ready nodes, in a queue by priority. */
  readonly ready: IndexedQueue
  /** The nodes placed so far. */
  readonly order: readonly number[]
  /** How many nodes have become ready (the arrival stamp of the next one). */
  readonly arrivals: number
}

/** What {@link topologicalSortAlgorithm} writes. */
export interface TopologicalSortChannels {
  readonly 'order/node': CountSteps
  readonly 'order/ready': TensorSteps<'int32'>
  readonly 'order/indegree': TensorSteps<'int32'>
}

/**
 * The channels of {@link topologicalSortAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { topologicalSortChannels } from 'omai-engine/graph'
 * Object.keys(topologicalSortChannels) // => ['order/node', 'order/ready', 'order/indegree']
 * ```
 */
export const topologicalSortChannels: ChannelTable<TopologicalSortChannels> = {
  'order/node': stepChannels.integer(orderContract['order/node'].description),
  'order/ready': stepChannels.int32(orderContract['order/ready'].description, 'ready'),
  'order/indegree': stepChannels.int32(orderContract['order/indegree'].description, 'nodes'),
}

/**
 * Kahn's topological sort as a steppable algorithm: each step places one ready node (one with no unordered
 * predecessor) and releases its successors. When nothing is ready while nodes remain, the graph has a cycle and the
 * run ends `diverged`.
 *
 * @param g - A directed graph.
 * @param options - The `rule` for choosing among ready nodes (default `'smallest'`, see {@link readyRules}).
 * @returns The algorithm.
 * @throws OmaiError with code `value` when the graph is undirected.
 * @concept topological-sort
 * @index algorithm Topological sort (Kahn).
 * @example
 * ```ts
 * import { digraph, topologicalSortAlgorithm } from 'omai-engine/graph'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(topologicalSortAlgorithm(digraph([[2, 0], [1, 0], [2, 1]])), { maxSteps: 10 })
 * [run.status, run.state.order] // => ['completed', [2, 1, 0]]
 * ```
 */
export function topologicalSortAlgorithm(
  g: Graph,
  options: { readonly rule?: 'smallest' | 'largest' | 'fifo' } = {},
): Algorithm<TopologicalState, OrderPath> {
  if (!g.directed) throw new OmaiError('value', 'topologicalSort: the graph is undirected')
  const rule = options.rule ?? 'smallest'
  const priority = readyRules.make({ kind: rule })
  /** The queued nodes with their priorities, in the order they will be taken. */
  const readyOf = (q: IndexedQueue): [number, number][] => {
    const nodes: [number, number][] = []
    for (let v = 0; v < g.n; v++) if (q.has(v)) nodes.push([v, q.priority(v) ?? 0])
    return nodes.sort((a, b) => a[1] - b[1] || a[0] - b[0])
  }
  return {
    name: 'graph/topological-sort',
    config: { nodes: g.n, rule },
    schema: loggedSchema(orderContract),
    init: () => {
      const indegree = Int32Array.from({ length: g.n }, (_, v) => (g.in.indptr[v + 1] ?? 0) - (g.in.indptr[v] ?? 0))
      const ready = new IndexedQueue(g.n)
      let arrivals = 0
      for (let v = 0; v < g.n; v++) if (indegree[v] === 0) ready.push(v, priority(v, arrivals++))
      return { indegree, ready, order: [], arrivals }
    },
    step: (s, ctx) => {
      const u = s.ready.pop()
      if (u === undefined) return s
      let arrivals = s.arrivals
      for (let k = g.out.indptr[u] ?? 0; k < (g.out.indptr[u + 1] ?? 0); k++) {
        const v = g.out.indices[k] ?? 0
        s.indegree[v] = (s.indegree[v] ?? 0) - 1
        if (s.indegree[v] === 0) s.ready.push(v, priority(v, arrivals++))
      }
      ;(s.order as number[]).push(u)
      if (ctx.wants('order/node')) ctx.log('order/node', u)
      if (ctx.wants('order/ready'))
        ctx.log(
          'order/ready',
          Int32Array.from(readyOf(s.ready), (r) => r[0]),
        )
      if (ctx.wants('order/indegree')) ctx.log('order/indegree', Int32Array.from(s.indegree))
      return { ...s, arrivals }
    },
    done: (s) => (s.ready.size > 0 ? undefined : s.order.length < g.n ? 'diverged' : 'completed'),
    reason: (s) => (s.order.length < g.n ? 'the graph has a cycle: its nodes have no order' : 'every node is ordered'),
    serialise: (s) => ({
      indegree: Array.from(s.indegree),
      ready: readyOf(s.ready),
      order: [...s.order],
      arrivals: s.arrivals,
    }),
    deserialise: (j) => {
      const o = j as unknown as {
        readonly indegree: readonly number[]
        readonly ready: readonly (readonly [number, number])[]
        readonly order: readonly number[]
        readonly arrivals: number
      }
      const ready = new IndexedQueue(g.n)
      for (const [v, p] of o.ready) ready.push(v, p)
      return { indegree: Int32Array.from(o.indegree), ready, order: [...o.order], arrivals: o.arrivals }
    },
  }
}

/**
 * A topological order of a directed acyclic graph (NetworkX lexicographical_topological_sort): Kahn's algorithm,
 * always taking the smallest available node, so the order is unique.
 *
 * @param g - A directed graph.
 * @param options - Tracing.
 * @returns The nodes in topological order.
 * @throws OmaiError with code `value` when the graph is undirected or has a cycle.
 * @concept topological-sort
 * @index function A topological order of a directed acyclic graph.
 * @example
 * ```ts
 * import { digraph, topologicalSort } from 'omai-engine/graph'
 * topologicalSort(digraph([[2, 0], [1, 0], [2, 1]])) // => [2, 1, 0]
 * ```
 */
export function topologicalSort(g: Graph, options: GraphRunOptions = {}): number[] {
  const run = { ...runFields(options), maxSteps: g.n + 1 }
  const { order } = runAlgorithm(topologicalSortAlgorithm(g), run).state
  if (order.length < g.n) throw new OmaiError('value', 'topologicalSort: the graph has a cycle')
  return [...order]
}

/**
 * Whether a graph is a directed acyclic graph (NetworkX is_directed_acyclic_graph).
 *
 * @param g - The graph.
 * @returns True for a directed graph without cycles (false for undirected graphs).
 * @example
 * ```ts
 * import { digraph, isDag } from 'omai-engine/graph'
 * [isDag(digraph([[0, 1], [1, 2]])), isDag(digraph([[0, 1], [1, 0]]))] // => [true, false]
 * ```
 */
export function isDag(g: Graph): boolean {
  return g.directed && findCycle(g) === null
}

/**
 * A cycle, as its edges in order (NetworkX find_cycle, which raises where this returns null). Directed graphs follow
 * edge directions; in undirected graphs a cycle has at least three nodes, or is a self-loop.
 *
 * @param g - The graph.
 * @param source - Search only from this node; omitted, from every node in index order.
 * @returns `[u, v]` edges forming a cycle, or null when there is none.
 * @example
 * ```ts
 * import { digraph, findCycle, graph } from 'omai-engine/graph'
 * findCycle(digraph([[0, 1], [1, 2], [2, 1]])) // => [[1, 2], [2, 1]]
 * findCycle(graph([[0, 1], [1, 2]])) // => null
 * ```
 */
export function findCycle(g: Graph, source?: NodeId): [number, number][] | null {
  const { parent, edges } = dfs(g, source)
  const back = edges.find((e) => e.kind === 'back')
  if (back === undefined) return null
  // Walk the tree from the back edge's source up to its target (an ancestor).
  const path: number[] = [back.source]
  for (let v = back.source; v !== back.target; ) {
    v = parent[v] ?? -1
    if (v < 0) break
    path.push(v)
  }
  path.reverse()
  const cycle: [number, number][] = []
  for (let i = 0; i + 1 < path.length; i++) cycle.push([path[i] ?? 0, path[i + 1] ?? 0])
  cycle.push([back.source, back.target])
  return cycle
}

/**
 * A two-colouring of a graph whose edges all join different colours, if there is one (NetworkX bipartite.color):
 * each component is coloured by breadth-first search from its smallest node, which gets colour 0. Edge directions are
 * ignored.
 *
 * @param g - The graph.
 * @returns Colour 0 or 1 per node, or null when the graph is not bipartite.
 * @concept bipartite-graphs
 * @example
 * ```ts
 * import { bipartiteColouring, cycleGraph } from 'omai-engine/graph'
 * bipartiteColouring(cycleGraph(4)) // => [0, 1, 0, 1]
 * bipartiteColouring(cycleGraph(3)) // => null
 * ```
 */
export function bipartiteColouring(g: Graph): number[] | null {
  const colour = new Int8Array(g.n).fill(-1)
  const adj = sides(g, 'both')
  for (let s = 0; s < g.n; s++) {
    if (colour[s] !== -1) continue
    colour[s] = 0
    const queue = [s]
    for (let head = 0; head < queue.length; head++) {
      const u = queue[head] ?? 0
      for (const a of adj) {
        for (let k = a.indptr[u] ?? 0; k < (a.indptr[u + 1] ?? 0); k++) {
          const v = a.indices[k] ?? 0
          if (colour[v] === -1) {
            colour[v] = 1 - (colour[u] ?? 0)
            queue.push(v)
          } else if (colour[v] === colour[u]) return null
        }
      }
    }
  }
  return Array.from(colour)
}

/**
 * Whether a graph is bipartite (NetworkX is_bipartite): no odd cycle, ignoring edge directions.
 *
 * @param g - The graph.
 * @returns True when the nodes split into two sets with every edge between them.
 * @concept bipartite-graphs
 * @example
 * ```ts
 * import { gridGraph, isBipartite, completeGraph } from 'omai-engine/graph'
 * [isBipartite(gridGraph(3, 3)), isBipartite(completeGraph(3))] // => [true, false]
 * ```
 */
export function isBipartite(g: Graph): boolean {
  return bipartiteColouring(g) !== null
}

/**
 * The nodes within `k` hops of a node, itself included (the receptive field of `k` rounds of message passing; NetworkX
 * single_source_shortest_path_length with a cutoff, or ego_graph).
 *
 * @param g - The graph.
 * @param v - The centre.
 * @param k - The number of hops.
 * @param options - Which edges to follow in a directed graph (default out-edges).
 * @returns The nodes, ascending.
 * @example
 * ```ts
 * import { kHopNeighbourhood, pathGraph } from 'omai-engine/graph'
 * kHopNeighbourhood(pathGraph(6), 2, 2) // => [0, 1, 2, 3, 4]
 * ```
 */
export function kHopNeighbourhood(
  g: Graph,
  v: NodeId,
  k: number,
  options: { readonly direction?: EdgeDirection } = {},
): number[] {
  return [...bfs(g, v, { ...options, maxDepth: k }).order].sort((a, b) => a - b)
}
