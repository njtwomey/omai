/**
 * Graph datasets: the karate club and Les Misérables networks, contextual stochastic block models for node
 * classification, a graph-classification set of random graphs labelled by family (Erdős-Rényi, Barabási-Albert,
 * Watts-Strogatz, grids, trees and more), sets whose classes or targets are known exactly (a motif among equal degrees,
 * one cycle or two, two communities or three, counted graph properties), small molecules read from SMILES, and kinship
 * knowledge-graph triples with planted rules.
 */

import { OmaiError } from '../base/index.ts'
import {
  type BareTruth,
  type DatasetGenerator,
  type DatasetMeta,
  type Generated,
  type GraphData,
  type GraphRecord,
  graphData,
  graphRecord,
  type NoTruthFields,
  type TripleData,
  type Truth,
  triples,
} from '../data/index.ts'
import { foldIn, type Key, normal, permutation, poisson, randint, uniform } from '../random/index.ts'
import { structure } from '../scene/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  asTensor,
  full,
  item,
  matmul,
  max,
  mul,
  ones,
  reshape,
  segmentSum,
  sum,
  type Tensor,
  toArray,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import {
  KARATE_CLUBS,
  KARATE_EDGES,
  KARATE_WEIGHTS,
  LES_MISERABLES_EDGES,
  LES_MISERABLES_NAMES,
  LES_MISERABLES_WEIGHTS,
} from './_data/graphs.data.ts'
import {
  formulaOf,
  MOLECULE_ELEMENTS,
  MOLECULES,
  molecularWeightOf,
  moleculeRecord,
  parseSmiles,
} from './_molecules.ts'
import { labels, matrix, stamp } from './_util.ts'

function pairs(flat: readonly number[]): number[][] {
  return Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i] ?? 0, flat[2 * i + 1] ?? 0])
}

/**
 * Zachary's karate club (1977): the friendships of 34 members of a club that split in two, with interaction counts as
 * edge weights and each member's eventual club (`Mr. Hi` or `Officer`) as node labels, the classic community
 * detection example.
 *
 * @returns The graph (one graph with node labels).
 * @index dataset Zachary's karate club graph.
 * @example
 * ```ts
 * import { karateClub } from 'omai-engine/datasets'
 * karateClub().graphs[0]?.edges.shape // => [78, 2]
 * ```
 */
export function karateClub(): GraphData {
  const clubs = KARATE_CLUBS.map((c) => (c === 'Mr. Hi' ? 0 : 1))
  return graphData(
    [graphRecord(pairs(KARATE_EDGES), { nNodes: 34, edgeWeights: KARATE_WEIGHTS as number[], nodeLabels: clubs })],
    {
      classes: ['Mr. Hi', 'Officer'],
      meta: {
        name: 'karateClub',
        description: "Zachary's karate club: 34 members, 78 friendships, and the two clubs it split into.",
        source: 'NetworkX karate_club_graph',
        citation:
          'Zachary (1977), An information flow model for conflict and fission in small groups, J. Anthropological Research 33(4).',
        licence: 'Public domain data (NetworkX, BSD-3-Clause)',
      },
    },
  )
}

/**
 * The co-appearance network of the characters of Les Misérables (Knuth, 1993): 77 characters, edges weighted by the
 * number of chapters in which two characters appear together.
 *
 * @returns The weighted graph with character names.
 * @index dataset Les Misérables co-appearance graph.
 * @example
 * ```ts
 * import { lesMiserables } from 'omai-engine/datasets'
 * lesMiserables().graphs[0]?.nNodes // => 77
 * ```
 */
export function lesMiserables(): GraphData {
  return graphData(
    [
      graphRecord(pairs(LES_MISERABLES_EDGES), {
        nNodes: LES_MISERABLES_NAMES.length,
        edgeWeights: LES_MISERABLES_WEIGHTS as number[],
        nodeNames: LES_MISERABLES_NAMES,
      }),
    ],
    {
      meta: {
        name: 'lesMiserables',
        description: 'Co-appearances of the characters of Les Miserables (Knuth, The Stanford GraphBase).',
        source: 'NetworkX les_miserables_graph',
        citation: 'Knuth (1993), The Stanford GraphBase, Addison-Wesley.',
        licence: 'Public domain data (NetworkX, BSD-3-Clause)',
      },
    },
  )
}

/** Sample the edges of a stochastic block model with block-pair probabilities `p`. */
function sbmEdges(k: Key, blocks: readonly number[], p: (a: number, b: number) => number): number[][] {
  const n = blocks.length
  const u = uniform(k, [(n * (n - 1)) / 2]).data
  const edges: number[][] = []
  let c = 0
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) if ((u[c++] ?? 1) < p(blocks[i] ?? 0, blocks[j] ?? 0)) edges.push([i, j])
  return edges
}

/** Options of {@link makeContextualSbm}. */
export interface ContextualSbmOptions {
  /** The number of nodes in each community. */
  readonly sizes: readonly number[]
  /** The probability of an edge between two nodes of the same community. */
  readonly pIn: number
  /** The probability of an edge between nodes of different communities (it may exceed `pIn`: heterophily). */
  readonly pOut: number
  /** `random` (default): communities assigned to nodes in a random order; `blocks`: nodes in community order. */
  readonly order?: 'random' | 'blocks'
  /** The number of Gaussian node features (default 8). */
  readonly features?: number
  /** The length of each community's feature mean (default 1). */
  readonly mu?: number
  /**
   * `random` (default): a random unit direction per community; `axis`: community `c` along axis `c` (modulo the
   * number of features), so the means are `mu e_c`.
   */
  readonly meanDirection?: 'random' | 'axis'
}

/** Nodes, edges, features and masks of a contextual block model with given communities and edge probabilities. */
function contextualBlockModel(
  k: Key,
  blocks: readonly number[],
  nBlocks: number,
  pIn: number,
  pOut: number,
  f: number,
  mu: number,
  direction: 'random' | 'axis',
  meta: Partial<DatasetMeta>,
) {
  const n = blocks.length
  const edges = sbmEdges(foldIn(k, 1), blocks, (a, b) => (a === b ? pIn : pOut))
  const means = Array.from({ length: nBlocks }, (_, c) => {
    if (direction === 'axis') return Array.from({ length: f }, (_, j) => (j === c % Math.max(1, f) ? 1 : 0))
    const v = Array.from(normal(foldIn(foldIn(k, 2), c), [f]).data)
    const norm = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1
    return v.map((x) => x / norm)
  })
  const z = normal(foldIn(k, 3), [n, f]).data
  const x = matrix(
    Float64Array.from(
      { length: n * f },
      (_, i) => mu * (means[blocks[Math.floor(i / Math.max(1, f))] ?? 0]?.[i % Math.max(1, f)] ?? 0) + (z[i] ?? 0),
    ),
    n,
    f,
  )
  const split = uniform(foldIn(k, 4), [n]).data
  const g = graphRecord(edges.length === 0 ? [] : edges, {
    nNodes: n,
    nodeLabels: [...blocks],
    ...(f > 0 ? { nodeFeatures: x } : {}),
  })
  return {
    data: graphData([g], {
      masks: {
        train: Array.from(split, (u) => u < 0.6),
        val: Array.from(split, (u) => u >= 0.6 && u < 0.8),
        test: Array.from(split, (u) => u >= 0.8),
      },
      classes: Array.from({ length: nBlocks }, (_, c) => `block${c}`),
      meta,
    }),
    truth: { clusters: labels(blocks), extra: { pIn, pOut, featureMeans: means, mu } },
  }
}

/**
 * A contextual stochastic block model (Deshpande et al., 2018) given by its edge probabilities: communities of the
 * given sizes, an edge within a community with probability `pIn` and across with `pOut` (heterophilous graphs have
 * `pOut > pIn`), node features `mu m_c + N(0, I)` around a unit mean per community (random, or along the axes), and
 * train, validation and test masks splitting the nodes 60/20/20. {@link blockModelProbabilities} turns a degree and a
 * homophily into the two probabilities.
 *
 * @param key - The random key.
 * @param options - Community sizes, edge probabilities, order, features and mean direction.
 * @returns The graph and its truth (communities, edge probabilities, feature means).
 * @throws OmaiError with code `value` for probabilities outside [0, 1] or no communities.
 * @index dataset Contextual block model by community sizes and edge probabilities.
 * @example
 * ```ts
 * import { makeContextualSbm } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const g = makeContextualSbm(key(0), { sizes: [3, 3], pIn: 1, pOut: 0, order: 'blocks', features: 2 })
 * g.data.graphs[0]?.edges.shape // => [6, 2]
 * ```
 */
export function makeContextualSbm(key: Key, options: ContextualSbmOptions): Generated<GraphData> {
  const { sizes, pIn, pOut } = options
  if (sizes.length === 0) throw new OmaiError('value', 'makeContextualSbm: no communities')
  if (!(pIn >= 0 && pIn <= 1 && pOut >= 0 && pOut <= 1))
    throw new OmaiError('value', 'makeContextualSbm: the edge probabilities must be in [0, 1]')
  const ordered = sizes.flatMap((m, c) => Array.from({ length: m }, () => c))
  const blocks =
    options.order === 'blocks'
      ? ordered
      : Array.from(permutation(foldIn(key, 0), ordered.length).data, (i) => ordered[i] ?? 0)
  const f = options.features ?? 8
  const knobs = { sizes: [...sizes], pIn, pOut, order: options.order ?? 'random', features: f }
  return contextualBlockModel(
    key,
    blocks,
    sizes.length,
    pIn,
    pOut,
    f,
    options.mu ?? 1,
    options.meanDirection ?? 'random',
    stamp('contextualSbm', contextualSbm.description, knobs),
  )
}

/** Options of {@link blockModelProbabilities}. */
export interface BlockModelDegreeOptions {
  /** The number of communities. */
  readonly classes: number
  /** The number of nodes in each community. */
  readonly blockSize: number
  /** The expected number of neighbours of a node. */
  readonly degree: number
  /** The expected share of a node's neighbours in its own community (edge homophily, in [0, 1]). */
  readonly homophily: number
}

/**
 * The edge probabilities of a block model with equal communities that give an expected degree `d` and an edge
 * homophily `h`: `pIn = h d / (B - 1)` and `pOut = (1 - h) d / ((K - 1) B)` for `K` communities of `B` nodes.
 *
 * @param options - Communities, their size, the degree and the homophily.
 * @returns The two probabilities.
 * @throws OmaiError with code `value` when a probability would exceed 1 or the sizes are too small.
 * @example
 * ```ts
 * import { blockModelProbabilities } from 'omai-engine/datasets'
 * blockModelProbabilities({ classes: 2, blockSize: 11, degree: 5, homophily: 0.8 }) // => { pIn: 0.4, pOut: 0.09090909090909091 }
 * ```
 */
export function blockModelProbabilities(options: BlockModelDegreeOptions): { pIn: number; pOut: number } {
  const { classes, blockSize, degree, homophily } = options
  if (!(classes >= 2 && blockSize >= 2 && homophily >= 0 && homophily <= 1 && degree >= 0))
    throw new OmaiError('value', 'blockModelProbabilities: needs two or more communities of two or more nodes')
  const pIn = (homophily * degree) / (blockSize - 1)
  const pOut = ((1 - homophily) * degree) / ((classes - 1) * blockSize)
  if (pIn > 1 || pOut > 1) throw new OmaiError('value', 'blockModelProbabilities: the degree is too high for the sizes')
  return { pIn, pOut }
}

/** The truth of {@link contextualSbm}. */
export type ContextualSbmTruth = Truth<
  NoTruthFields,
  {
    readonly pIn: number
    readonly pOut: number
    readonly featureMeans: number[][]
    readonly mu: number
  }
>

/**
 * A contextual stochastic block model (Deshpande et al., 2018): `blocks` equal communities, edges with probability
 * `p_in` within and `p_out` between communities (set by the average degree and the signal `lambda`), and node
 * features `mu m_c + N(0, I)` around a unit mean per community (random, or along the axes). Train, validation and test
 * masks split the nodes 60/20/20. The truth has the communities, the edge probabilities and the feature means, so graph
 * and feature information can be traded off exactly. {@link makeContextualSbm} takes the sizes and the edge
 * probabilities directly.
 *
 * @index dataset Contextual stochastic block model graph.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { contextualSbm } from 'omai-engine/datasets'
 * generate(contextualSbm, { knobs: { nodes: 60, features: 4 } }).data.graphs[0]?.nodeFeatures?.shape // => [60, 4]
 * ```
 */
export const contextualSbm: DatasetGenerator<GraphData, ContextualSbmTruth> = {
  name: 'contextualSbm',
  kind: 'graph',
  description: 'A stochastic block model with Gaussian node features that depend on the community.',
  knobs: dict({
    nodes: int(2, 20_000, { label: 'nodes', description: 'The number of nodes.', default: 300 }),
    blocks: int(2, 50, { label: 'communities', description: 'The number of communities.', default: 2 }),
    degree: real(0.1, 1000, {
      description: 'The expected number of edges per node.',
      default: 10,
      label: 'average degree',
    }),
    lambda: real(0, 50, {
      description: 'How much likelier edges within a community are than across (0: no signal).',
      default: 2,
      label: 'graph signal',
    }),
    features: int(0, 1000, {
      label: 'feature dimensions',
      description: 'The number of Gaussian node features.',
      default: 8,
    }),
    mu: real(0, 50, {
      description: 'How far apart the communities’ feature means are (0: no signal).',
      default: 1,
      label: 'feature signal',
    }),
    order: choice(['random', 'blocks'], {
      description: 'Communities assigned to nodes at random, or nodes in community order.',
      default: 'random',
      label: 'node order',
    }),
    meanDirection: choice(['random', 'axis'], {
      description: 'Each community’s feature mean along a random unit direction, or along its own axis.',
      default: 'random',
      label: 'feature mean direction',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['nodes'] as number
    const kb = knobs['blocks'] as number
    const d = knobs['degree'] as number
    const lam = knobs['lambda'] as number
    const blocks =
      knobs['order'] === 'blocks'
        ? Array.from({ length: n }, (_, i) => Math.min(kb - 1, Math.floor((i * kb) / n)))
        : Array.from(permutation(foldIn(k, 0), n).data, (i) => i % kb)
    // Average degree d with c_in - c_out = lambda sqrt(d) (scaled by the number of blocks).
    const cIn = Math.min(n, d + (lam * Math.sqrt(d) * (kb - 1)) / kb)
    const cOut = Math.max(0, d - (lam * Math.sqrt(d)) / kb)
    return contextualBlockModel(
      k,
      blocks,
      kb,
      Math.min(1, cIn / n),
      Math.min(1, cOut / n),
      knobs['features'] as number,
      knobs['mu'] as number,
      knobs['meanDirection'] === 'axis' ? 'axis' : 'random',
      stamp('contextualSbm', contextualSbm.description, knobs),
    )
  },
}

/** The graph families of {@link familyGraph}. */
export type GraphFamily =
  | 'erdosRenyi'
  | 'barabasiAlbert'
  | 'wattsStrogatz'
  | 'grid'
  | 'cycle'
  | 'path'
  | 'star'
  | 'complete'
  | 'tree'
  | 'geometric'

/** All graph families, in label order. */
export const GRAPH_FAMILIES: readonly GraphFamily[] = [
  'erdosRenyi',
  'barabasiAlbert',
  'wattsStrogatz',
  'grid',
  'cycle',
  'path',
  'star',
  'complete',
  'tree',
  'geometric',
]

/**
 * One random graph from a family: Erdős-Rényi (edge probability `p`), Barabási-Albert (`m` edges per new node),
 * Watts-Strogatz (ring of degree `2m` rewired with probability `p`), a grid, cycle, path, star or complete graph, a
 * uniform random labelled tree (from a Prüfer sequence) or a random geometric graph in the unit square (radius `r`).
 *
 * @param key - The random key.
 * @param family - The family.
 * @param n - The number of nodes.
 * @param options - `p`, `m` and `r` (defaults 0.2, 2 and 0.3).
 * @returns The graph.
 * @throws OmaiError with code `value` for an unknown family.
 * @index dataset A random graph from a chosen family.
 * @example
 * ```ts
 * import { familyGraph } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * familyGraph(key(0), 'tree', 10).edges.shape // => [9, 2]
 * ```
 */
export function familyGraph(
  key: Key,
  family: GraphFamily,
  n: number,
  options: { readonly p?: number; readonly m?: number; readonly r?: number } = {},
): GraphRecord {
  const p = options.p ?? 0.2
  const m = Math.max(1, Math.min(options.m ?? 2, n - 1))
  const edges: number[][] = []
  const seen = new Set<string>()
  const add = (a: number, b: number) => {
    if (a === b) return
    const [i, j] = a < b ? [a, b] : [b, a]
    const id = `${i},${j}`
    if (seen.has(id)) return
    seen.add(id)
    edges.push([i, j])
  }
  switch (family) {
    case 'erdosRenyi': {
      const u = uniform(key, [(n * (n - 1)) / 2]).data
      let c = 0
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if ((u[c++] ?? 1) < p) add(i, j)
      break
    }
    case 'barabasiAlbert': {
      const ends: number[] = []
      for (let i = 0; i <= m && i < n; i++)
        for (let j = 0; j < i; j++) {
          add(j, i)
          ends.push(i, j)
        }
      for (let v = m + 1; v < n; v++) {
        const targets = new Set<number>()
        for (let t = 0; targets.size < m && t < 100 * m; t++) {
          const r = Math.floor((uniform(foldIn(foldIn(key, v), t), [1]).data[0] ?? 0) * ends.length)
          targets.add(ends[r] ?? 0)
        }
        for (const t of targets) {
          add(v, t)
          ends.push(v, t)
        }
      }
      break
    }
    case 'wattsStrogatz': {
      const u = uniform(foldIn(key, 0), [n * m]).data
      const r = randint(foldIn(key, 1), [n * m], 0, n).data
      for (let i = 0; i < n; i++) {
        for (let s = 1; s <= m; s++) {
          const c = i * m + s - 1
          add(i, (u[c] ?? 1) < p ? (r[c] ?? 0) : (i + s) % n)
        }
      }
      break
    }
    case 'grid': {
      const w = Math.max(1, Math.round(Math.sqrt(n)))
      for (let i = 0; i < n; i++) {
        if ((i + 1) % w !== 0 && i + 1 < n) add(i, i + 1)
        if (i + w < n) add(i, i + w)
      }
      break
    }
    case 'cycle':
      for (let i = 0; i < n; i++) if (n > 2 || i < n - 1) add(i, (i + 1) % n)
      break
    case 'path':
      for (let i = 0; i + 1 < n; i++) add(i, i + 1)
      break
    case 'star':
      for (let i = 1; i < n; i++) add(0, i)
      break
    case 'complete':
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) add(i, j)
      break
    case 'tree': {
      if (n === 2) add(0, 1)
      if (n > 2) {
        const prufer = Array.from(randint(key, [n - 2], 0, n).data)
        const degree = toFlat(full([n], 1))
        for (const v of prufer) degree[v] = (degree[v] ?? 1) + 1
        for (const v of prufer) {
          const leaf = degree.indexOf(1)
          add(leaf, v)
          degree[leaf] = 0
          degree[v] = (degree[v] ?? 1) - 1
        }
        const last = degree.flatMap((d, i) => (d === 1 ? [i] : []))
        add(last[0] ?? 0, last[1] ?? 0)
      }
      break
    }
    case 'geometric': {
      const r = options.r ?? 0.3
      const pts = uniform(key, [n, 2]).data
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++)
          if (Math.hypot((pts[2 * i] ?? 0) - (pts[2 * j] ?? 0), (pts[2 * i + 1] ?? 0) - (pts[2 * j + 1] ?? 0)) <= r)
            add(i, j)
      return graphRecord(edges, { nNodes: n, nodeFeatures: matrix(pts, n, 2) })
    }
    default:
      throw new OmaiError('value', `familyGraph: unknown family ${String(family)}`)
  }
  return graphRecord(edges, { nNodes: n })
}

/**
 * A graph-classification dataset of random graphs labelled by their family (Erdős-Rényi, Barabási-Albert,
 * Watts-Strogatz, grids, cycles, paths, stars, complete graphs, trees and geometric graphs), with sizes uniform between
 * `minNodes` and `maxNodes`, for testing what graph neural networks can tell apart.
 *
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { graphFamilies } from 'omai-engine/datasets'
 * generate(graphFamilies, { knobs: { graphs: 20 } }).data.classes?.length // => 10
 * ```
 */
export const graphFamilies: DatasetGenerator<GraphData, BareTruth> = {
  name: 'graphFamilies',
  kind: 'graph',
  description: 'Random graphs from ten families, labelled by family.',
  knobs: dict({
    graphs: int(1, 100_000, { label: 'graphs', description: 'The number of graphs.', default: 200 }),
    minNodes: int(3, 10_000, { label: 'fewest nodes', description: 'The smallest graph size.', default: 10 }),
    maxNodes: int(3, 10_000, { label: 'most nodes', description: 'The largest graph size.', default: 30 }),
  }),
  generate: (k, knobs) => {
    const g = knobs['graphs'] as number
    const lo = knobs['minNodes'] as number
    const hi = Math.max(lo, knobs['maxNodes'] as number)
    const fam = randint(foldIn(k, 0), [g], 0, GRAPH_FAMILIES.length).data
    const sizes = randint(foldIn(k, 1), [g], lo, hi + 1).data
    const graphs = Array.from(fam, (f, i) =>
      familyGraph(foldIn(foldIn(k, 2), i), GRAPH_FAMILIES[f] as GraphFamily, sizes[i] ?? lo),
    )
    return {
      data: graphData(graphs, {
        graphLabels: Array.from(fam),
        classes: GRAPH_FAMILIES,
        meta: stamp('graphFamilies', graphFamilies.description, knobs),
      }),
      truth: { clusters: labels(Array.from(fam)) },
    }
  },
}

/** Nodes renamed by a random permutation, so that a node's number says nothing, and the order of the edges with it. */
function shuffled(key: Key, edges: readonly (readonly [number, number])[], n: number) {
  const name = toFlat(permutation(key, n))
  return {
    name,
    edges: edges.map(([u, v]): [number, number] => [name[u] as number, name[v] as number]),
  }
}

/** Zeros and ones in turn, in a random order: `g` graphs, half of each of two classes. */
const halves = (key: Key, g: number): number[] => toFlat(permutation(key, g)).map((i) => i % 2)

const MOTIF_CLASSES = ['house', 'bipartite'] as const

/**
 * The two motifs of {@link motifGraphs}, on five nodes with six edges each and the degrees 3, 3, 2, 2, 2: the house (a
 * square with a roof), where the two nodes of degree three are joined and there is a triangle, and the complete
 * bipartite graph K(2, 3), where they are not and there is none.
 */
const MOTIFS: readonly (readonly (readonly [number, number])[])[] = [
  [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [0, 4],
    [1, 4],
  ],
  [
    [0, 2],
    [0, 3],
    [0, 4],
    [1, 2],
    [1, 3],
    [1, 4],
  ],
]

/**
 * Graphs told apart by one small motif: a random tree with a house or a K(2, 3) hung from one of its nodes by an edge.
 * The two classes have the same number of nodes and edges and the same degrees, so no count of them separates the
 * classes; only how the edges are arranged does. Node labels mark the five nodes of the motif, which is what a model
 * that explains its answer should point at.
 *
 * @index dataset Trees with a house or bipartite motif, equal degrees.
 * @example
 * ```ts
 * import { generate, stackGraphs } from 'omai-engine/data'
 * import { motifGraphs } from 'omai-engine/datasets'
 * const { data } = generate(motifGraphs, { knobs: { graphs: 6, nodes: 12 } })
 * stackGraphs(data.graphs).shape // => [6, 12, 13]
 * ```
 */
export const motifGraphs: DatasetGenerator<GraphData, BareTruth> = {
  name: 'motifGraphs',
  kind: 'graph',
  description: 'Random trees carrying a house or a complete bipartite motif, with equal degrees in both classes.',
  knobs: dict({
    graphs: int(2, 100_000, { label: 'graphs', description: 'The number of graphs.', default: 200 }),
    nodes: int(7, 1000, { label: 'nodes', description: 'The nodes of each graph, motif included.', default: 16 }),
  }),
  generate: (k, knobs) => {
    const g = knobs['graphs'] as number
    const n = knobs['nodes'] as number
    const classOf = halves(foldIn(k, 0), g)
    const graphs = classOf.map((cls, i) => {
      const own = foldIn(foldIn(k, 1), i)
      const tree = toArray(familyGraph(foldIn(own, 0), 'tree', n - 5).edges) as [number, number][]
      const motif = (MOTIFS[cls] as (typeof MOTIFS)[number]).map(([u, v]): [number, number] => [u + n - 5, v + n - 5])
      // The bridge runs from any node of the tree to the motif's node 4, which neighbours two of the three it shares
      // the other motif's degrees with: the roof of the house, a middle node of K(2, 3). So it gets degree three in
      // both classes.
      const [from = 0] = toFlat(randint(foldIn(own, 1), [1], 0, n - 5))
      const made = shuffled(foldIn(own, 2), [...tree, [from, n - 1], ...motif], n)
      const inMotif = toFlat(zeros([n], { dtype: 'int32' }))
      for (let v = n - 5; v < n; v++) inMotif[made.name[v] as number] = 1
      return graphRecord(made.edges, { nNodes: n, nodeLabels: inMotif })
    })
    return {
      data: graphData(graphs, {
        graphLabels: classOf,
        classes: MOTIF_CLASSES,
        meta: stamp('motifGraphs', motifGraphs.description, knobs),
      }),
      truth: { clusters: labels(classOf) },
    }
  },
}

/**
 * Graphs that are one cycle, or two cycles of half the length: every node of every graph has two neighbours, so message
 * passing that starts from the same value at every node gives all nodes the same vector, and graphs of one size cannot
 * be told apart (it is no stronger than the Weisfeiler-Leman test: one hexagon against two triangles). Walks can: how
 * often a random walk comes back to where it started depends on the length of its cycle. A walk of eight steps sees a
 * cycle longer than that much as a straight line, which is why the graphs are small unless asked for otherwise.
 *
 * @index dataset One cycle or two half cycles: beyond plain message passing.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { cycleSplitGraphs } from 'omai-engine/datasets'
 * generate(cycleSplitGraphs, { knobs: { graphs: 4 } }).data.classes // => ['one cycle', 'two cycles']
 * ```
 */
export const cycleSplitGraphs: DatasetGenerator<GraphData, BareTruth> = {
  name: 'cycleSplitGraphs',
  kind: 'graph',
  description: 'Graphs that are one cycle or two cycles of half the length, every node of degree two.',
  knobs: dict({
    graphs: int(2, 100_000, { label: 'graphs', description: 'The number of graphs.', default: 100 }),
    minNodes: int(6, 1000, { label: 'fewest nodes', description: 'The smallest graph size.', default: 6 }),
    maxNodes: int(6, 1000, { label: 'most nodes', description: 'The largest graph size.', default: 10 }),
  }),
  generate: (k, knobs) => {
    const g = knobs['graphs'] as number
    // Even sizes, so that the two cycles of a graph are as long as each other.
    const lo = Math.ceil((knobs['minNodes'] as number) / 2)
    const hi = Math.max(lo, Math.floor((knobs['maxNodes'] as number) / 2))
    const classOf = halves(foldIn(k, 0), g)
    // Both classes draw their sizes from the same values, so the size says nothing.
    const sizes = toFlat(randint(foldIn(k, 1), [g], lo, hi + 1)).map((half) => 2 * half)
    const graphs = classOf.map((cls, i) => {
      const n = sizes[i] as number
      const length = cls === 0 ? n : n / 2
      const edges = [...Array(n).keys()].map((v): [number, number] => [v, v - (v % length) + ((v + 1) % length)])
      return graphRecord(shuffled(foldIn(foldIn(k, 2), i), edges, n).edges, { nNodes: n })
    })
    return {
      data: graphData(graphs, {
        graphLabels: classOf,
        classes: ['one cycle', 'two cycles'],
        meta: stamp('cycleSplitGraphs', cycleSplitGraphs.description, knobs),
      }),
      truth: { clusters: labels(classOf) },
    }
  },
}

/**
 * Graphs of two or three communities with the same number of nodes and the same expected degree, so the number of edges
 * does not give the class away. Node labels are the communities, which is what a learnt pooling such as DiffPool can be
 * checked against.
 *
 * @index dataset Graphs of two or three communities, equal average degree.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { communityGraphs } from 'omai-engine/datasets'
 * generate(communityGraphs, { knobs: { graphs: 4 } }).data.graphs[0]?.nNodes // => 24
 * ```
 */
export const communityGraphs: DatasetGenerator<GraphData, BareTruth> = {
  name: 'communityGraphs',
  kind: 'graph',
  description: 'Block-model graphs of two or three communities with the same expected degree.',
  knobs: dict({
    graphs: int(2, 100_000, { label: 'graphs', description: 'The number of graphs.', default: 100 }),
    nodes: int(12, 600, { label: 'nodes', description: 'The nodes of each graph.', default: 24 }),
    degree: real(0.5, 100, { label: 'average degree', description: 'The expected edges at a node.', default: 6 }),
    homophily: real(0, 1, {
      label: 'homophily',
      description: 'The share of a node’s edges that stay in its community.',
      default: 0.9,
    }),
  }),
  generate: (k, knobs) => {
    const g = knobs['graphs'] as number
    const n = knobs['nodes'] as number
    const degree = knobs['degree'] as number
    const homophily = knobs['homophily'] as number
    const classOf = halves(foldIn(k, 0), g)
    const graphs = classOf.map((cls, i) => {
      const communities = cls + 2
      // Communities differ in size by at most one node; the probabilities are set for their average.
      const size = n / communities
      const { pIn, pOut } = blockModelProbabilities({ classes: communities, blockSize: size, degree, homophily })
      const own = foldIn(foldIn(k, 1), i)
      const blocks = toFlat(permutation(foldIn(own, 0), n)).map((v) => v % communities)
      const edges = sbmEdges(foldIn(own, 1), blocks, (a, b) => (a === b ? pIn : pOut))
      return graphRecord(edges, { nNodes: n, nodeLabels: blocks })
    })
    return {
      data: graphData(graphs, {
        graphLabels: classOf,
        classes: ['two communities', 'three communities'],
        meta: stamp('communityGraphs', communityGraphs.description, knobs),
      }),
      truth: { clusters: labels(classOf) },
    }
  },
}

/** The properties of a graph that {@link graphProperties} can ask for. */
export type GraphProperty = 'edges' | 'triangles' | 'meanDegree' | 'maxDegree'

/** Every property of one undirected graph without repeated edges or self-loops. */
function propertiesOf(edges: readonly (readonly [number, number])[], n: number): Record<GraphProperty, number> {
  const at = asTensor(
    edges.flatMap(([u, v]) => [u * n + v, v * n + u]),
    'int32',
  ) as Tensor<'int32'>
  const a = reshape(segmentSum(ones([2 * edges.length]), at, n * n), [n, n])
  const degrees = sum(a, 1)
  return {
    edges: edges.length,
    triangles: item(sum(mul(matmul(a, a), a)) as Tensor) / 6,
    meanDegree: (2 * edges.length) / n,
    maxDegree: item(max(degrees) as Tensor),
  }
}

/** The truth of {@link graphProperties}. */
export type GraphPropertiesTruth = Truth<
  NoTruthFields,
  {
    readonly edges: number[]
    readonly triangles: number[]
    readonly meanDegree: number[]
    readonly maxDegree: number[]
  }
>

/**
 * Graph regression with exact answers: random graphs of varied size and density, the target one of their edges,
 * triangles, average degree or highest degree. Each asks something else of a network's pooling: a sum counts edges, a
 * mean gives the average degree, a maximum the highest.
 *
 * @index dataset Random graphs whose target is a counted graph property.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { graphProperties } from 'omai-engine/datasets'
 * const { data } = generate(graphProperties, { knobs: { graphs: 5, property: 'edges' } })
 * data.graphLabels?.shape // => [5]
 * ```
 */
export const graphProperties: DatasetGenerator<GraphData, GraphPropertiesTruth> = {
  name: 'graphProperties',
  kind: 'graph',
  description: 'Random graphs of varied size and density with a counted property as the target.',
  knobs: dict({
    graphs: int(1, 100_000, { label: 'graphs', description: 'The number of graphs.', default: 200 }),
    minNodes: int(3, 1000, { label: 'fewest nodes', description: 'The smallest graph size.', default: 8 }),
    maxNodes: int(3, 1000, { label: 'most nodes', description: 'The largest graph size.', default: 20 }),
    property: choice(['edges', 'triangles', 'meanDegree', 'maxDegree'], {
      label: 'target',
      description: 'The property of the graph to predict.',
      default: 'triangles',
    }),
  }),
  generate: (k, knobs) => {
    const g = knobs['graphs'] as number
    const lo = knobs['minNodes'] as number
    const hi = Math.max(lo, knobs['maxNodes'] as number)
    const sizes = toFlat(randint(foldIn(k, 0), [g], lo, hi + 1))
    const densities = toFlat(uniform(foldIn(k, 1), [g]))
    const made = sizes.map((n, i) => {
      // An edge probability between 0.1 and 0.5.
      const p = 0.1 + 0.4 * (densities[i] as number)
      const edges = sbmEdges(foldIn(foldIn(k, 2), i), toFlat(zeros([n])), () => p) as [number, number][]
      return { graph: graphRecord(edges, { nNodes: n }), properties: propertiesOf(edges, n) }
    })
    const all = (name: GraphProperty): number[] => made.map((m) => m.properties[name])
    return {
      data: graphData(
        made.map((m) => m.graph),
        {
          graphLabels: all(knobs['property'] as GraphProperty),
          meta: stamp('graphProperties', graphProperties.description, knobs),
        },
      ),
      truth: {
        extra: {
          edges: all('edges'),
          triangles: all('triangles'),
          meanDegree: all('meanDegree'),
          maxDegree: all('maxDegree'),
        },
      },
    }
  },
}

/**
 * Small molecules as heavy-atom graphs, read from SMILES: node labels are elements, edge labels bond types (single,
 * double, triple, aromatic), and each molecule is labelled aromatic or not. The truth gives every molecule's name,
 * formula (with implicit hydrogens), molecular weight and ring count (the cyclomatic number of its graph).
 *
 * @returns The graphs and their exact properties.
 * @index dataset Small molecules as graphs.
 * @example
 * ```ts
 * import { smallMolecules } from 'omai-engine/datasets'
 * const m = smallMolecules()
 * (m.truth.extra?.['formulas'] as string[])[m.data.graphs.length - 2] // => 'C8H10N4O2'
 * ```
 */
export function smallMolecules(): Generated<GraphData> {
  const parsed = MOLECULES.map((m) => parseSmiles(m.smiles))
  const graphs = parsed.map(moleculeRecord)
  const formulas = parsed.map(formulaOf)
  const weights = parsed.map(molecularWeightOf)
  const ringCounts = parsed.map((p) => p.bonds.length - p.atoms.length + 1)
  const aromaticLabel = parsed.map((p) => (p.aromatic.some(Boolean) ? 1 : 0))
  return {
    data: graphData(graphs, {
      graphLabels: aromaticLabel,
      classes: ['aliphatic', 'aromatic'],
      meta: {
        name: 'smallMolecules',
        description: `${MOLECULES.length} common small molecules as heavy-atom graphs, labelled aromatic or not.`,
        source: 'omai (SMILES of common molecules)',
        licence: 'Public domain (chemical facts)',
      },
    }),
    truth: {
      extra: {
        names: MOLECULES.map((m) => m.name),
        smiles: MOLECULES.map((m) => m.smiles),
        formulas,
        molecularWeights: weights,
        ringCounts,
        elements: MOLECULE_ELEMENTS,
        bondTypes: ['single', 'double', 'triple', 'aromatic'],
      },
    },
  }
}

const RELATIONS = ['parentOf', 'childOf', 'spouseOf', 'siblingOf', 'grandparentOf', 'auntOrUncleOf'] as const

/** The truth of {@link kinshipTriples}. */
export type KinshipTriplesTruth = Truth<
  NoTruthFields,
  {
    readonly allTriples: [number, number, number][]
    readonly heldOut: [number, number, number][]
    readonly rules: string[]
  }
>

/**
 * Knowledge-graph triples from random family trees with planted rules (kinship-style link prediction): couples have
 * Poisson numbers of children over several generations, and the relations `parentOf`, `childOf`, `spouseOf`,
 * `siblingOf`, `grandparentOf` and `auntOrUncleOf` are all derived from `parentOf` and `spouseOf` by fixed rules.
 * A fraction of the true triples is observed; the truth holds every true triple, the held-out ones and the rules.
 *
 * @index dataset Knowledge-graph triples of family relations.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { kinshipTriples } from 'omai-engine/datasets'
 * generate(kinshipTriples).data.relationNames.length // => 6
 * ```
 */
export const kinshipTriples: DatasetGenerator<TripleData, KinshipTriplesTruth> = {
  name: 'kinshipTriples',
  kind: 'triples',
  description: 'Family-tree triples whose relations follow fixed rules, partly observed.',
  knobs: dict({
    families: int(1, 1000, { label: 'families', description: 'The number of family trees.', default: 5 }),
    generations: int(2, 8, { label: 'generations', description: 'The depth of each family tree.', default: 3 }),
    children: real(0.5, 6, {
      description: 'The mean number of children per couple.',
      default: 2,
      label: 'mean children per couple',
    }),
    observed: real(0.01, 1, {
      description: 'The fraction of true triples observed (the rest are to be inferred).',
      default: 0.8,
      label: 'fraction of true triples observed',
    }),
  }),
  generate: (k, knobs) => {
    const parents = new Map<number, number[]>()
    const spouses: [number, number][] = []
    let next = 0
    let salt = 0
    for (let f = 0; f < (knobs['families'] as number); f++) {
      let couples: [number, number][] = [[next, next + 1]]
      spouses.push([next, next + 1])
      next += 2
      for (let g = 1; g < (knobs['generations'] as number); g++) {
        const nextCouples: [number, number][] = []
        for (const [a, b] of couples) {
          const kids = poisson(foldIn(k, salt++), knobs['children'] as number, [1]).data[0] ?? 0
          for (let c = 0; c < kids; c++) {
            const child = next++
            parents.set(child, [a, b])
            const spouse = next++
            spouses.push([child, spouse])
            nextCouples.push([child, spouse])
          }
        }
        couples = nextCouples
      }
    }
    const facts = new Set<string>()
    const fact = (h: number, r: number, t: number) => facts.add(`${h},${r},${t}`)
    const childrenOf = new Map<number, number[]>()
    for (const [c, ps] of parents) for (const p of ps) childrenOf.set(p, [...(childrenOf.get(p) ?? []), c])
    for (const [c, ps] of parents)
      for (const p of ps) {
        fact(p, 0, c)
        fact(c, 1, p)
        for (const gp of parents.get(p) ?? []) fact(gp, 4, c)
        for (const sib of childrenOf.get(p) ?? []) if (sib !== c) fact(c, 3, sib)
      }
    for (const [a, b] of spouses) {
      fact(a, 2, b)
      fact(b, 2, a)
    }
    // Aunts and uncles: siblings of a parent (and their spouses).
    for (const [c, ps] of parents)
      for (const p of ps)
        for (const gp of parents.get(p) ?? [])
          for (const au of childrenOf.get(gp) ?? []) {
            if (au === p) continue
            fact(au, 5, c)
            for (const [a, b] of spouses) if (a === au) fact(b, 5, c)
          }
    const all = [...facts]
      .map((s) => s.split(',').map(Number) as [number, number, number])
      .sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2])
    const u = uniform(foldIn(k, 999_999), [all.length]).data
    const seen = all.filter((_, i) => (u[i] ?? 1) < (knobs['observed'] as number))
    const held = all.filter((_, i) => (u[i] ?? 1) >= (knobs['observed'] as number))
    const names = Array.from({ length: next }, (_, i) => `person${i}`)
    return {
      data: triples(
        seen.map((t) => t[0]),
        seen.map((t) => t[1]),
        seen.map((t) => t[2]),
        {
          entityNames: names,
          relationNames: RELATIONS,
          meta: stamp('kinshipTriples', kinshipTriples.description, knobs),
        },
      ),
      truth: {
        structure: structure(
          'knowledge-graph-rules',
          RELATIONS.map((r) => ({ id: r, label: r, role: 'other' as const })),
          [
            { from: 'parentOf', to: 'childOf' },
            { from: 'parentOf', to: 'grandparentOf' },
            { from: 'parentOf', to: 'siblingOf' },
            { from: 'siblingOf', to: 'auntOrUncleOf' },
            { from: 'spouseOf', to: 'auntOrUncleOf' },
          ],
        ),
        extra: {
          allTriples: all,
          heldOut: held,
          rules: [
            'childOf(x, y) <- parentOf(y, x)',
            'grandparentOf(x, z) <- parentOf(x, y), parentOf(y, z)',
            'siblingOf(x, y) <- parentOf(z, x), parentOf(z, y), x != y',
            'auntOrUncleOf(x, y) <- siblingOf(x, z), parentOf(z, y)',
            'auntOrUncleOf(x, y) <- spouseOf(x, w), siblingOf(w, z), parentOf(z, y)',
            'spouseOf(x, y) <- spouseOf(y, x)',
          ],
        },
      },
    }
  },
}
