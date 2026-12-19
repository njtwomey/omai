/**
 * Connectivity structure of graphs: connected components (weak or strong for directed graphs, by Tarjan's or Kosaraju's
 * algorithm), the condensation of a directed graph into a DAG of strongly connected components, and for undirected
 * graphs the articulation points, bridges and biconnected components, following scipy.sparse.csgraph and NetworkX.
 */

import { OmaiError } from '../base/index.ts'
import { arange, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { partitionFromLabels } from './_build.ts'
import { runFields } from './_run.ts'
import { biconnectivityAlgorithm, componentMethods } from './component-algorithms.ts'
import { type Graph, type GraphRunOptions, graph } from './graph.ts'

/**
 * A partition of the nodes into components: a label per node and the members of each component. Components are
 * numbered in order of their smallest node, and members are sorted, so the result is canonical.
 */
export interface Components {
  readonly count: number
  readonly labels: Int32Array
  readonly components: readonly (readonly number[])[]
}

/**
 * Connected components (scipy.sparse.csgraph.connected_components, NetworkX connected_components): for a directed
 * graph, weakly connected by default, or strongly connected with `connection: 'strong'`.
 *
 * @param g - The graph.
 * @param options - `connection`: `'weak'` (default) or `'strong'` (directed graphs only).
 * @returns The canonical partition.
 * @concept connected-components
 * @index function Connected components.
 * @example
 * ```ts
 * import { connectedComponents, graph } from 'omai-engine/graph'
 * const c = connectedComponents(graph([[0, 1], [2, 3]], { nodes: 5 }))
 * c.count // => 3
 * c.components // => [[0, 1], [2, 3], [4]]
 * ```
 */
export function connectedComponents(g: Graph, options: { readonly connection?: 'weak' | 'strong' } = {}): Components {
  if (options.connection === 'strong' && g.directed) return stronglyConnectedComponents(g)
  const label = new Int32Array(g.n).fill(-1)
  const sides = g.directed ? [g.out, g.in] : [g.out]
  let c = 0
  for (let s = 0; s < g.n; s++) {
    if (label[s] !== -1) continue
    label[s] = c
    const queue = [s]
    for (let head = 0; head < queue.length; head++) {
      const u = queue[head] ?? 0
      for (const a of sides) {
        for (let k = a.indptr[u] ?? 0; k < (a.indptr[u + 1] ?? 0); k++) {
          const v = a.indices[k] ?? 0
          if (label[v] === -1) {
            label[v] = c
            queue.push(v)
          }
        }
      }
    }
    c++
  }
  return partitionFromLabels(label)
}

/**
 * Whether a graph is connected (weakly, for a directed graph); the empty graph is not, as in NetworkX.
 *
 * @param g - The graph.
 * @returns True when there is one component.
 * @example
 * ```ts
 * import { graph, isConnected } from 'omai-engine/graph'
 * [isConnected(graph([[0, 1], [1, 2]])), isConnected(graph([[0, 1]], { nodes: 3 }))] // => [true, false]
 * ```
 */
export function isConnected(g: Graph): boolean {
  return g.n > 0 && connectedComponents(g).count === 1
}

/**
 * Strongly connected components (NetworkX strongly_connected_components, scipy's connected_components with
 * `connection='strong'`) by Tarjan's single-pass lowlink algorithm (default) or Kosaraju's two passes; both give the
 * same canonical partition. An undirected graph's strong components are its connected components.
 *
 * @param g - The graph.
 * @param options - `method`: `'tarjan'` (default) or `'kosaraju'`, and tracing.
 * @returns The canonical partition.
 * @concept connected-components
 * @reference R. Tarjan, Depth-first search and linear graph algorithms, SIAM J. Computing 1 (1972).
 * @index function Strongly connected components by Tarjan's single-pass lowlink algorithm or Kosaraju's two passes.
 * @example
 * ```ts
 * import { digraph, stronglyConnectedComponents } from 'omai-engine/graph'
 * const g = digraph([[0, 1], [1, 0], [1, 2], [2, 3], [3, 2]])
 * stronglyConnectedComponents(g).components // => [[0, 1], [2, 3]]
 * stronglyConnectedComponents(g, { method: 'kosaraju' }).count // => 2
 * ```
 */
export function stronglyConnectedComponents(
  g: Graph,
  options: { readonly method?: 'tarjan' | 'kosaraju' } & GraphRunOptions = {},
): Components {
  if (!g.directed) return connectedComponents(g)
  const alg = componentMethods.make({ kind: options.method ?? 'tarjan' })(g)
  const run = { ...runFields(options), maxSteps: 4 * g.n + 2 * g.out.indices.length + 8 }
  const { state } = runAlgorithm(alg, run)
  return partitionFromLabels(state.component)
}

/**
 * Whether a directed graph is strongly connected (every node reaches every other).
 *
 * @param g - The graph.
 * @returns True when there is one strong component.
 * @example
 * ```ts
 * import { cycleGraph, isStronglyConnected, pathGraph } from 'omai-engine/graph'
 * [isStronglyConnected(cycleGraph(4, { directed: true })), isStronglyConnected(pathGraph(3, { directed: true }))] // => [true, false]
 * ```
 */
export function isStronglyConnected(g: Graph): boolean {
  return g.n > 0 && stronglyConnectedComponents(g).count === 1
}

/** The result of {@link condensation}. */
export interface Condensation {
  /** The directed acyclic graph of strong components; node data records each component's `members`. */
  readonly graph: Graph
  /** The component of each original node. */
  readonly mapping: Int32Array
  readonly components: readonly (readonly number[])[]
}

/**
 * The condensation of a directed graph (NetworkX condensation): each strongly connected component contracted to a
 * node, giving a directed acyclic graph with an edge between components whenever some edge joins their members.
 *
 * @param g - A directed graph.
 * @returns The component DAG, the mapping from nodes to components, and the members.
 * @throws OmaiError with code `value` for an undirected graph.
 * @example
 * ```ts
 * import { condensation, digraph } from 'omai-engine/graph'
 * const c = condensation(digraph([[0, 1], [1, 0], [1, 2], [2, 3], [3, 2], [0, 3]]))
 * c.graph.edges.map((e) => [e.source, e.target]) // => [[0, 1]]
 * ```
 */
export function condensation(g: Graph): Condensation {
  if (!g.directed) throw new OmaiError('value', 'condensation: the graph is undirected')
  const scc = stronglyConnectedComponents(g)
  const edges: [number, number][] = []
  const seen = new Set<string>()
  for (const e of g.edges) {
    const a = scc.labels[e.source] ?? 0
    const b = scc.labels[e.target] ?? 0
    const key = `${a},${b}`
    if (a !== b && !seen.has(key)) {
      seen.add(key)
      edges.push([a, b])
    }
  }
  edges.sort((p, q) => p[0] - q[0] || p[1] - q[1])
  const nodeData = scc.components.map((members) => ({ members: [...members] }))
  return {
    graph: graph(edges, { nodes: scc.count, directed: true, nodeData }),
    mapping: scc.labels,
    components: scc.components,
  }
}

/** Articulation points, bridges and biconnected components from one Hopcroft-Tarjan search. */
interface Biconnectivity {
  readonly cut: Uint8Array
  readonly bridges: [number, number][]
  readonly blocks: [number, number][][]
}

function biconnectivity(g: Graph, where: string, options: GraphRunOptions): Biconnectivity {
  if (g.directed) throw new OmaiError('value', `${where}: the graph must be undirected`)
  const run = { ...runFields(options), maxSteps: 4 * g.n + 4 * g.out.indices.length + 8 }
  const { state } = runAlgorithm(biconnectivityAlgorithm(g), run)
  return { cut: state.cut, bridges: state.bridges, blocks: state.blocks }
}

/**
 * The articulation points (cut vertices) of an undirected graph: the nodes whose removal disconnects their component
 * (NetworkX articulation_points), by the Hopcroft-Tarjan lowpoint search.
 *
 * @param g - An undirected graph.
 * @param options - Tracing.
 * @returns The articulation points, ascending.
 * @throws OmaiError with code `value` for a directed graph.
 * @concept biconnectivity
 * @example
 * ```ts
 * import { articulationPoints, barbellGraph } from 'omai-engine/graph'
 * articulationPoints(barbellGraph(3, 1)) // => [2, 3, 4]
 * ```
 */
export function articulationPoints(g: Graph, options: GraphRunOptions = {}): number[] {
  const { cut } = biconnectivity(g, 'articulationPoints', options)
  return toFlat(arange(g.n)).filter((v) => cut[v] === 1)
}

/**
 * The bridges of an undirected graph: the edges whose removal disconnects their component (NetworkX bridges).
 *
 * @param g - An undirected graph.
 * @param options - Tracing.
 * @returns The bridges as `[u, v]` with `u < v`, sorted.
 * @throws OmaiError with code `value` for a directed graph.
 * @concept biconnectivity
 * @example
 * ```ts
 * import { barbellGraph, bridges } from 'omai-engine/graph'
 * bridges(barbellGraph(3, 1)) // => [[2, 3], [3, 4]]
 * ```
 */
export function bridges(g: Graph, options: GraphRunOptions = {}): [number, number][] {
  return biconnectivity(g, 'bridges', options).bridges.sort((p, q) => p[0] - q[0] || p[1] - q[1])
}

/** A biconnected component: its nodes and its edges. */
export interface BiconnectedComponent {
  readonly nodes: readonly number[]
  readonly edges: readonly (readonly [number, number])[]
}

/**
 * The biconnected components (blocks) of an undirected graph: the maximal subgraphs that stay connected after removing
 * any one node (NetworkX biconnected_components and biconnected_component_edges). Every edge lies in exactly one block;
 * a bridge is a block of its own; isolated nodes and self-loops belong to none.
 *
 * @param g - An undirected graph.
 * @param options - Tracing.
 * @returns The blocks, each with sorted nodes and sorted `[u, v]` (`u < v`) edges, ordered by their node lists.
 * @throws OmaiError with code `value` for a directed graph.
 * @concept biconnectivity
 * @example
 * ```ts
 * import { barbellGraph, biconnectedComponents } from 'omai-engine/graph'
 * biconnectedComponents(barbellGraph(3, 1)).map((b) => b.nodes) // => [[0, 1, 2], [2, 3], [3, 4], [4, 5, 6]]
 * ```
 */
export function biconnectedComponents(g: Graph, options: GraphRunOptions = {}): BiconnectedComponent[] {
  const { blocks } = biconnectivity(g, 'biconnectedComponents', options)
  const out = blocks.map((block) => {
    const edges = block
      .map(([u, v]): [number, number] => [Math.min(u, v), Math.max(u, v)])
      .sort((p, q) => p[0] - q[0] || p[1] - q[1])
    const nodes = [...new Set(block.flat())].sort((p, q) => p - q)
    return { nodes, edges }
  })
  const lexical = (p: readonly number[], q: readonly number[]): number => {
    for (let i = 0; i < Math.min(p.length, q.length); i++) if (p[i] !== q[i]) return (p[i] ?? 0) - (q[i] ?? 0)
    return p.length - q.length
  }
  return out.sort((p, q) => lexical(p.nodes, q.nodes))
}
