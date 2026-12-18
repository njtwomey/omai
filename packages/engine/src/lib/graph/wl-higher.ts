/**
 * Weisfeiler-Lehman tests beyond colour refinement of nodes: the folklore 2-dimensional test, which colours every ordered
 * pair of nodes and refines it by the pairs of colours through every third node, and subgraph refinement, which runs
 * colour refinement on a bag of subgraphs of each graph. Both separate graphs that 1-WL cannot, such as two triangles and
 * a hexagon.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  any,
  asTensor,
  bincount,
  cast,
  concat,
  expandDims,
  full,
  item,
  less,
  mul,
  notEqual,
  reshape,
  sort,
  stack,
  sum,
  swapaxes,
  type Tensor,
  toArray,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { type Graph, graph, hasEdge, neighbours, subgraph } from './graph.ts'
import { weisfeilerLehmanJoint } from './isomorphism.ts'

/** Number the distinct keys of several lists, in the sorted order of the keys. */
function canonical(lists: readonly (readonly string[])[]): { readonly ids: number[][]; readonly count: number } {
  const distinct = [...new Set(lists.flat())].sort()
  const number = new Map(distinct.map((key, id) => [key, id]))
  return { ids: lists.map((list) => list.map((key) => number.get(key) as number)), count: distinct.length }
}

/** The labels of the pairs: the two nodes' labels and whether each points to the other. */
function atoms(graphs: readonly Graph[], labels: readonly ArrayLike<string | number>[] | undefined): string[][] {
  return graphs.map((g, i) => {
    const label = (v: number): string | number => (labels === undefined ? 0 : (labels[i]?.[v] ?? ''))
    const keys: string[] = []
    for (let u = 0; u < g.n; u++)
      for (let v = 0; v < g.n; v++)
        keys.push(
          u === v
            ? JSON.stringify(['node', label(u), hasEdge(g, u, u)])
            : JSON.stringify(['pair', label(u), label(v), hasEdge(g, u, v), hasEdge(g, v, u)]),
        )
    return keys
  })
}

/** Per graph, how many pairs have each colour: `[graphs, classes]`. */
function histogramsOf(colours: readonly Tensor[], classes: number): Tensor {
  return stack(
    colours.map((c) => bincount(reshape(c, [-1]), classes)),
    0,
  ) as Tensor
}

/** The first round each pair of graphs is told apart, kept once set. */
function toldApart(at: Tensor, histograms: Tensor, round: number): Tensor {
  const differ = any(notEqual(expandDims(histograms, 1), expandDims(histograms, 0)), 2)
  return cast(where(differ, where(less(at, 0), round, at), at), 'int32') as Tensor
}

/** The state of {@link folkloreWeisfeilerLehmanAlgorithm}. */
export interface PairColourState {
  /** Rounds of refinement made. */
  readonly t: number
  /** The colour of each ordered pair of nodes, one `[n, n]` int32 matrix per graph. */
  readonly colours: readonly Tensor[]
  /** The number of distinct colours over all graphs. */
  readonly classes: number
  /** How many pairs of each graph have each colour, `[graphs, classes]`. */
  readonly histograms: Tensor
  /** Whether the last round split no colour class. */
  readonly stable: boolean
  /** The first round at which graphs i and j have different histograms, or -1, `[graphs, graphs]`. */
  readonly distinguishedAt: Tensor
}

/** What {@link folkloreWeisfeilerLehmanAlgorithm} records at every step. */
export interface PairColourChannels {
  readonly classes: CountSteps
  readonly separated: CountSteps
  readonly colours: TensorSteps<'int32'>
}

/** The channels of {@link folkloreWeisfeilerLehmanAlgorithm}, for `observedRun`. */
export const folkloreWeisfeilerLehmanChannels: ChannelTable<PairColourChannels> = {
  classes: stepChannels.integer('number of distinct pair colours', 'higher'),
  separated: stepChannels.integer('pairs of graphs told apart', 'higher'),
  colours: stepChannels.int32('the colour of every ordered pair of nodes, graph after graph', 'pairs'),
}

/** Options of the 2-dimensional test. */
export interface PairColourOptions {
  /** Initial node labels, one list per graph (default: all the same). */
  readonly nodeLabels?: readonly ArrayLike<string | number>[]
}

/** The first state of the 2-dimensional test and one round of it, shared by the algorithm and the function. */
function pairRefinement(
  graphs: readonly Graph[],
  options: PairColourOptions,
): { readonly first: () => PairColourState; readonly round: (s: PairColourState) => PairColourState } {
  if (graphs.length === 0) throw new OmaiError('value', 'folkloreWeisfeilerLehman2: no graphs')
  if (options.nodeLabels !== undefined && options.nodeLabels.length !== graphs.length)
    throw new OmaiError('value', 'folkloreWeisfeilerLehman2: one list of node labels per graph')
  const matrices = (ids: readonly (readonly number[])[]): Tensor[] =>
    ids.map((row, i) => reshape(asTensor(row, 'int32'), [graphs[i]?.n ?? 0, graphs[i]?.n ?? 0]) as Tensor)
  const first = (): PairColourState => {
    const { ids, count } = canonical(atoms(graphs, options.nodeLabels))
    const colours = matrices(ids)
    const histograms = histogramsOf(colours, count)
    const never = full([graphs.length, graphs.length], -1, { dtype: 'int32' })
    const distinguishedAt = toldApart(never, histograms, 0)
    return { t: 0, colours, classes: count, histograms, stable: false, distinguishedAt }
  }
  const round = (s: PairColourState): PairColourState => {
    const K = s.classes
    const keys = s.colours.map((c) => {
      const n = c.shape[0] as number
      const own = cast(c, 'float64')
      // codes[u, v, w] = colour(u, w) K + colour(w, v), sorted over w: the multiset of the walks through w.
      const codes = add(mul(reshape(own, [n, 1, n]), K), reshape(swapaxes(own, 0, 1), [1, n, n]))
      const signature = concat([reshape(own, [n, n, 1]), sort(codes, 2)], 2)
      return (toArray(reshape(signature, [n * n, n + 1])) as number[][]).map((row) => row.join(','))
    })
    const { ids, count } = canonical(keys)
    const colours = matrices(ids)
    const histograms = histogramsOf(colours, count)
    return {
      t: s.t + 1,
      colours,
      classes: count,
      histograms,
      stable: count === s.classes,
      distinguishedAt: toldApart(s.distinguishedAt, histograms, s.t + 1),
    }
  }
  return { first, round }
}

/**
 * The folklore 2-dimensional Weisfeiler-Lehman test as a stepped {@link Algorithm}: the colour of a pair (u, v) starts as
 * what u and v are and whether they are joined, and each step replaces it by its colour with the multiset, over all w, of
 * the colours of (u, w) and (w, v). Colours are numbered jointly over the graphs. It ends when no class splits.
 *
 * @param graphs - The graphs.
 * @param options - Initial node labels.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for no graphs or a label list per graph missing.
 * @index algorithm Folklore 2-dimensional Weisfeiler-Lehman refinement of node pairs.
 * @example
 * ```ts
 * import { cycleGraph, folkloreWeisfeilerLehmanAlgorithm, graph } from 'omai-engine/graph'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { toArray } from 'omai-engine/tensor'
 * const triangles = graph([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
 * const { state } = runAlgorithm(folkloreWeisfeilerLehmanAlgorithm([cycleGraph(6), triangles]), { maxSteps: 40 })
 * toArray(state.distinguishedAt) // => [[-1, 1], [1, -1]]
 * ```
 */
export function folkloreWeisfeilerLehmanAlgorithm(
  graphs: readonly Graph[],
  options: PairColourOptions = {},
): Algorithm<PairColourState, keyof PairColourChannels> {
  const { first, round } = pairRefinement(graphs, options)
  const pairs = graphs.reduce((s, g) => s + g.n * g.n, 0)
  const flat = (colours: readonly Tensor[]): Tensor =>
    concat(
      colours.map((c) => reshape(c, [-1])),
      0,
    ) as Tensor
  return {
    name: 'folklore-weisfeiler-lehman-2',
    config: { graphs: graphs.length, labelled: options.nodeLabels !== undefined },
    schema: channels({
      metrics: {
        classes: { description: folkloreWeisfeilerLehmanChannels.classes.description, direction: 'higher' },
        separated: { description: folkloreWeisfeilerLehmanChannels.separated.description, direction: 'higher' },
      },
      tensors: {
        colours: { role: 'state', description: folkloreWeisfeilerLehmanChannels.colours.description, shape: ['pairs'] },
      },
    }),
    init: first,
    step: round,
    done: (s) => (s.stable ? 'converged' : undefined),
    observe: (s): ObservationOf<PairColourChannels> => ({
      metrics: {
        classes: s.classes,
        separated: (item(sum(cast(less(s.distinguishedAt, 0), 'float64'))) * -1 + graphs.length ** 2) / 2,
      },
      tensors: { colours: { role: 'state', value: flat(s.colours), shape: [pairs] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as PairColourState,
  }
}

/** The result of {@link folkloreWeisfeilerLehman2}. */
export interface PairColourResult {
  /** `pairColours[round][graph]`: the `[n, n]` colours; round 0 holds the initial ones. */
  readonly pairColours: readonly (readonly Tensor[])[]
  /** The number of distinct colours after each round. */
  readonly classes: readonly number[]
  /** `histograms[round]`: `[graphs, classes]`, the pairs of each graph with each colour. */
  readonly histograms: readonly Tensor[]
  /** Whether the last round split no colour class. */
  readonly stable: boolean
  /** The first round at which graphs i and j differ, or -1, `[graphs, graphs]`. */
  readonly distinguishedAt: Tensor
}

/**
 * The folklore 2-dimensional Weisfeiler-Lehman test on several graphs, with every round kept. It tells apart more graphs
 * than colour refinement of nodes (two triangles from a hexagon), though not strongly regular graphs with the same
 * parameters.
 *
 * @param graphs - The graphs.
 * @param options - Initial node labels and the most rounds to make (default: until stable).
 * @returns The pair colours, class counts and histograms of every round and when each pair of graphs was told apart.
 * @index function Folklore 2-WL test of several graphs, round by round.
 * @example
 * ```ts
 * import { cycleGraph, folkloreWeisfeilerLehman2, graph } from 'omai-engine/graph'
 * const triangles = graph([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
 * folkloreWeisfeilerLehman2([cycleGraph(6), triangles]).distinguishedAt // => [[-1, 1], [1, -1]]
 * ```
 */
export function folkloreWeisfeilerLehman2(
  graphs: readonly Graph[],
  options: PairColourOptions & { readonly rounds?: number } = {},
): PairColourResult {
  const { first, round } = pairRefinement(graphs, options)
  const limit = options.rounds ?? graphs.reduce((s, g) => s + g.n * g.n, 0) + 1
  let state = first()
  const history = [state]
  while (history.length <= limit && !state.stable) {
    state = round(state)
    history.push(state)
  }
  return {
    pairColours: history.map((s) => s.colours),
    classes: history.map((s) => s.classes),
    histograms: history.map((s) => s.histograms),
    stable: state.stable,
    distinguishedAt: state.distinguishedAt,
  }
}

/** How a graph is turned into a bag of subgraphs. */
export type SubgraphPolicy = 'node-deleted' | 'edge-deleted' | 'node-marked' | 'ego'

/** Options of {@link subgraphBag}. */
export interface SubgraphBagOptions {
  /** Delete each node or edge in turn, mark each node in turn, or take each node's neighbourhood (default `'node-deleted'`). */
  readonly policy?: SubgraphPolicy
  /** The radius of the `'ego'` neighbourhoods (default 1). */
  readonly radius?: number
}

/** A bag of subgraphs with their node marks. */
export interface SubgraphBag {
  readonly graphs: readonly Graph[]
  /** Per subgraph, 1 for the node it is centred on or marks and 0 for the rest `[n]`. */
  readonly marks: readonly Tensor[]
}

/**
 * The bag of subgraphs a subgraph network or test reads in place of one graph.
 *
 * @param g - The graph.
 * @param options - The policy and the ego radius.
 * @returns The subgraphs and their node marks: one per node, or one per edge for `'edge-deleted'`.
 * @index function Bags of subgraphs: node- or edge-deleted, node-marked or ego.
 * @example
 * ```ts
 * import { cycleGraph, subgraphBag } from 'omai-engine/graph'
 * subgraphBag(cycleGraph(5)).graphs.map((h) => [h.n, h.edges.length])[0] // => [4, 3]
 * ```
 */
export function subgraphBag(g: Graph, options: SubgraphBagOptions = {}): SubgraphBag {
  const policy = options.policy ?? 'node-deleted'
  const radius = options.radius ?? 1
  if (!(Number.isInteger(radius) && radius >= 0))
    throw new OmaiError('value', 'subgraphBag: radius must be a non-negative integer')
  const nodes = Array.from({ length: g.n }, (_, v) => v)
  const marked = (of: readonly number[], centre: number): Tensor =>
    asTensor(
      of.map((v) => (v === centre ? 1 : 0)),
      'int32',
    ) as Tensor
  if (policy === 'edge-deleted') {
    const bag = g.edges.map((_, skip) =>
      graph(
        g.edges.filter((_, k) => k !== skip).map((e) => [e.source, e.target, e.weight]),
        { nodes: g.n, directed: g.directed },
      ),
    )
    return { graphs: bag, marks: bag.map(() => marked(nodes, -1)) }
  }
  const members = nodes.map((v) => {
    if (policy === 'node-deleted') return nodes.filter((u) => u !== v)
    if (policy === 'node-marked') return nodes
    const seen = new Set([v])
    let edge = [v]
    for (let r = 0; r < radius; r++) {
      edge = edge.flatMap((u) => neighbours(g, u)).filter((u) => !seen.has(u) && Boolean(seen.add(u)))
    }
    return [...seen].sort((a, b) => a - b)
  })
  return {
    graphs: members.map((keep) => subgraph(g, keep)),
    marks: members.map((keep, v) => marked(keep, policy === 'node-deleted' ? -1 : v)),
  }
}

/** The result of {@link subgraphWeisfeilerLehman}. */
export interface SubgraphWlResult {
  /** Per graph, how many of its subgraphs fall in each class of colour histogram, `[graphs, classes]`. */
  readonly histograms: Tensor
  /** Per graph, the class of each of its subgraphs. */
  readonly subgraphClasses: readonly Tensor[]
  /** Whether graphs i and j have different bags, `[graphs, graphs]` of booleans. */
  readonly distinguished: Tensor
}

/**
 * Subgraph Weisfeiler-Lehman: colour refinement run on every subgraph of every graph at once, then each graph described
 * by how many of its subgraphs end with each colour histogram. It tells apart graphs that refinement of the whole graph
 * cannot.
 *
 * @param graphs - The graphs.
 * @param options - The policy and radius of {@link subgraphBag}, and the rounds of refinement (default: until stable).
 * @returns The histogram of subgraph classes per graph and which pairs differ.
 * @index function Subgraph Weisfeiler-Lehman over bags of subgraphs.
 * @example
 * ```ts
 * import { cycleGraph, graph, subgraphWeisfeilerLehman } from 'omai-engine/graph'
 * const triangles = graph([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
 * subgraphWeisfeilerLehman([cycleGraph(6), triangles]).distinguished // => [[false, true], [true, false]]
 * ```
 */
export function subgraphWeisfeilerLehman(
  graphs: readonly Graph[],
  options: SubgraphBagOptions & { readonly rounds?: number } = {},
): SubgraphWlResult {
  if (graphs.length === 0) throw new OmaiError('value', 'subgraphWeisfeilerLehman: no graphs')
  const bags = graphs.map((g) => subgraphBag(g, options))
  const all = bags.flatMap((bag) => bag.graphs)
  if (all.length === 0) throw new OmaiError('value', 'subgraphWeisfeilerLehman: the bags are empty')
  const wl = weisfeilerLehmanJoint(all, {
    nodeLabels: bags.flatMap((bag) => bag.marks.map((m) => toArray(m) as number[])),
    ...(options.rounds === undefined ? {} : { rounds: options.rounds }),
  })
  const final = wl.histograms[wl.histograms.length - 1] as number[][]
  let at = 0
  const keys = bags.map((bag) => bag.graphs.map(() => (final[at++] as number[]).join(',')))
  const { ids, count } = canonical(keys)
  const subgraphClasses = ids.map((row) => asTensor(row, 'int32') as Tensor)
  const histograms = histogramsOf(subgraphClasses, count)
  return {
    histograms,
    subgraphClasses,
    distinguished: any(notEqual(expandDims(histograms, 1), expandDims(histograms, 0)), 2) as Tensor,
  }
}
