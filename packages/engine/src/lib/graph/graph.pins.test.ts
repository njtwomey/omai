/**
 * The results of the graph algorithms that the speed fixes of December 2026 rewrote (breadth-first search, maximal
 * independent sets, closeness, betweenness and eccentricity, Louvain and Leiden, graph construction and the dense
 * Laplacian, the random graph generators), pinned to the values the code gave before: each case is run and its result,
 * and the tape of the stepped algorithms with a checkpoint at every step, is compared bit for bit through a digest. A
 * failure here means a result moved, not that a test was too strict.
 */
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { type Algorithm, iterate, policies, recorder, runAlgorithm, snapshotOf } from '../trace/index.ts'
import { fastMoves, levelGraph, louvainMoves, quality, totalWeight } from './_levels.ts'
import {
  averageShortestPathLength,
  barabasiAlbertGraph,
  betweennessAlgorithm,
  betweennessCentrality,
  bfs,
  bfsAlgorithm,
  center,
  closenessCentrality,
  diameter,
  digraph,
  type EdgeInput,
  eccentricity,
  edgeBetweennessAlgorithm,
  edgeBetweennessCentrality,
  edgeList,
  erdosRenyiGraph,
  type Graph,
  girvanNewman,
  gnmRandomGraph,
  graph,
  greedyColouring,
  gridGraph,
  karateClubGraph,
  laplacian,
  leiden,
  leidenAlgorithm,
  louvain,
  louvainAlgorithm,
  maximalIndependentSet,
  maximalIndependentSetAlgorithm,
  pathGraph,
  periphery,
  petersenGraph,
  radius,
  randomDag,
  reverse,
  shortestPathCounts,
  stochasticBlockModel,
  subgraph,
  toDirected,
  toUndirected,
} from './index.ts'

/** A value as text, for comparing results bit for bit: typed arrays by name, -0 and the non-finite numbers spelled out. */
function canonical(x: unknown): string {
  const spell = (v: number): number | string => (Object.is(v, -0) ? '-0' : Number.isFinite(v) ? v : String(v))
  return JSON.stringify(x, (_k, v: unknown) => {
    if (ArrayBuffer.isView(v) && !(v instanceof DataView)) {
      return { type: v.constructor.name, values: Array.from(v as unknown as ArrayLike<number>, spell) }
    }
    if (typeof v === 'number') return spell(v)
    if (v instanceof Map) return { map: [...v.entries()] }
    if (v instanceof Set) return { set: [...v] }
    return v
  })
}

/** A 53-bit hash of the text of a result and its length. */
function digest(x: unknown): string {
  const text = canonical(x)
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i)
    h1 = Math.imul(h1 ^ c, 2654435761)
    h2 = Math.imul(h2 ^ c, 1597334677)
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
  return `${(4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16)}:${text.length}`
}

/** The result of a call, or the message it threw. */
function measure(f: () => unknown): unknown {
  try {
    return f()
  } catch (e) {
    return `throws: ${(e as Error).message}`
  }
}

const gs: Record<string, Graph> = {
  path30: pathGraph(30),
  grid56: gridGraph(5, 6),
  ba60: barabasiAlbertGraph(key(1), 60, 2),
  er50: erdosRenyiGraph(key(2), 50, 0.06),
  erd40: erdosRenyiGraph(key(3), 40, 0.06, { directed: true }),
  petersen: petersenGraph(),
  karate: karateClubGraph(),
  loops: graph(
    [
      [0, 0],
      [0, 1],
      [1, 2],
      [2, 2],
      [3, 4],
      [5, 5],
    ],
    { nodes: 8 },
  ),
  wtd: graph([
    [0, 1, 4],
    [0, 2, 1],
    [1, 2, 2],
    [1, 3, 5],
    [2, 3, 8],
    [4, 5, 3],
    [6, 7, 0.5],
  ]),
  wtdd: digraph([
    [0, 1, 4],
    [0, 2, 1],
    [1, 2, 2],
    [1, 3, 5],
    [2, 3, 8],
    [3, 0, 1],
    [4, 5, 3],
  ]),
  ties: graph([
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 3],
    [3, 4],
    [3, 5],
    [4, 6],
    [5, 6],
  ]),
  zero: digraph([
    [0, 1, 0],
    [1, 2, 0],
    [0, 2, 0],
    [2, 3, 1],
    [1, 3, 1],
  ]),
}
const sbm = stochasticBlockModel(
  key(20),
  [20, 20, 20],
  [
    [0.4, 0.02, 0.02],
    [0.02, 0.4, 0.02],
    [0.02, 0.02, 0.4],
  ],
)
const ba150 = barabasiAlbertGraph(key(12), 150, 3)
const ba150w = graph(edgeList(ba150).map(([u, v], i): [number, number, number] => [u, v, 1 + ((i * 7) % 5)]))

/** Everything a run put on the tape, with a checkpoint at every step. */
function tape<S, K extends string>(alg: Algorithm<S, K>): unknown {
  const rec = recorder()
  const r = runAlgorithm(alg, {
    maxSteps: 100_000,
    tracer: rec,
    policy: { ...policies.debug, checkpoints: true, checkpointInterval: 1 },
  })
  return { status: r.status, steps: r.steps, events: rec.events }
}

/** The state after each step, each copied when it was current. */
function states<S, K extends string>(alg: Algorithm<S, K>): string[] {
  return Array.from(iterate(alg, { maxSteps: 100_000 }), (x) => canonical(snapshotOf(alg, x.state)))
}

/** The state encoded for a checkpoint after each step. */
function serialised<S, K extends string>(alg: Algorithm<S, K>): string[] {
  return Array.from(iterate(alg, { maxSteps: 100_000 }), (x) => canonical(alg.serialise?.(x.state)))
}

function fastMovesFrom(g: Graph, kind: 'cpm' | 'modularity', resolution: number, start: 'zero' | 'two'): unknown {
  const level = levelGraph(g, true)
  const q = quality(level, kind, resolution, totalWeight(level))
  const labels = Int32Array.from({ length: level.n }, (_, i) => (start === 'zero' ? 0 : i % 2))
  let next = 2 * level.n
  let fresh = 0
  const order = Array.from({ length: level.n }, (_, i) => (i * 7) % level.n)
  const moved = fastMoves(level, labels, q, order, () => {
    fresh++
    return next++
  })
  return { moved, fresh, labels }
}

function louvainMovesFrom(g: Graph, resolution: number): unknown {
  const level = levelGraph(g, true)
  const q = quality(level, 'modularity', resolution, totalWeight(level))
  const labels = Int32Array.from({ length: level.n }, (_, i) => i % 2)
  const moved = louvainMoves(
    level,
    labels,
    q,
    Array.from({ length: level.n }, (_, i) => (i * 7) % level.n),
  )
  return { moved, labels }
}

const duplicates: EdgeInput[] = [
  [0, 1, 2],
  [1, 0, 3],
  [1, 2, 1],
  [0, 1, 7],
  [2, 2, 1],
  [2, 2, 4],
]
const er1500 = erdosRenyiGraph(key(30), 1500, 0.004)
const sbmProbs = [
  [0.5, 0.1, 0.2],
  [0.1, 0.7, 0.3],
  [0.2, 0.3, 0.4],
]
const gens = (n: number, p: number, directed: boolean): Graph => erdosRenyiGraph(key(40 + n), n, p, { directed })

const cases: Record<string, () => unknown> = {
  // Breadth-first search
  'bfs/ba60': () => bfs(gs.ba60 as Graph, 0),
  'bfs/ba60/three sources': () => bfs(gs.ba60 as Graph, [0, 5, 3]),
  'bfs/erd40/both': () => bfs(gs.erd40 as Graph, 4, { direction: 'both' }),
  'bfs/erd40/in': () => bfs(gs.erd40 as Graph, 4, { direction: 'in' }),
  'bfs/path30/depth 2': () => bfs(gs.path30 as Graph, 2, { maxDepth: 2 }),
  'bfs/path30/depth 0': () => bfs(gs.path30 as Graph, 2, { maxDepth: 0 }),
  'bfs/loops': () => bfs(gs.loops as Graph, 0),
  'bfs/path 2000': () => bfs(pathGraph(2000), 0),
  'bfs/tape/ba60': () => tape(bfsAlgorithm(gs.ba60 as Graph, 0)),
  'bfs/states/grid56': () => states(bfsAlgorithm(gs.grid56 as Graph, [0, 3])),
  // Maximal independent sets
  'mis/petersen': () => maximalIndependentSet(gs.petersen as Graph),
  'mis/petersen/random': () => maximalIndependentSet(gs.petersen as Graph, { key: key(5) }),
  'mis/ba60': () => maximalIndependentSet(gs.ba60 as Graph),
  'mis/ba60/random': () => maximalIndependentSet(gs.ba60 as Graph, { key: key(1) }),
  'mis/er50/forced': () => maximalIndependentSet(gs.er50 as Graph, { nodes: [49] }),
  'mis/erd40': () => maximalIndependentSet(gs.erd40 as Graph),
  'mis/loops': () => maximalIndependentSet(gs.loops as Graph),
  'mis/ba500': () => maximalIndependentSet(barabasiAlbertGraph(key(9), 500, 3)),
  'mis/ba500/random': () => maximalIndependentSet(barabasiAlbertGraph(key(9), 500, 3), { key: key(3) }),
  'mis/er400/forced': () => maximalIndependentSet(erdosRenyiGraph(key(10), 400, 0.02), { nodes: [3, 7] }),
  'mis/path 400': () => maximalIndependentSet(pathGraph(400)),
  'mis/tape/ba60': () => tape(maximalIndependentSetAlgorithm(gs.ba60 as Graph)),
  'mis/tape/erd40/random': () => tape(maximalIndependentSetAlgorithm(gs.erd40 as Graph, { key: key(5) })),
  'mis/states/karate': () => states(maximalIndependentSetAlgorithm(gs.karate as Graph)),
  'mis/states/loops/forced': () =>
    states(maximalIndependentSetAlgorithm(gs.loops as Graph, { nodes: [7], key: key(6) })),
  'mis/checkpoints/ba70': () => serialised(maximalIndependentSetAlgorithm(barabasiAlbertGraph(key(11), 70, 2))),
  'colouring/independent-set/ba60': () => greedyColouring(gs.ba60 as Graph, { strategy: 'independent-set' }),
  // Closeness, betweenness, eccentricity
  'closeness/erd40': () => closenessCentrality(gs.erd40 as Graph),
  'closeness/loops': () => closenessCentrality(gs.loops as Graph),
  'closeness/wtd/weighted': () => closenessCentrality(gs.wtd as Graph, { weighted: true }),
  'closeness/wtdd/weighted': () => closenessCentrality(gs.wtdd as Graph, { weighted: true, wfImproved: false }),
  'closeness/ba150': () => closenessCentrality(ba150),
  'closeness/ba150w': () => closenessCentrality(ba150w, { weighted: true }),
  'betweenness/ba60': () => betweennessCentrality(gs.ba60 as Graph),
  'betweenness/erd40': () => betweennessCentrality(gs.erd40 as Graph),
  'betweenness/ties/endpoints': () => betweennessCentrality(gs.ties as Graph, { endpoints: true }),
  'betweenness/wtd/weighted': () => betweennessCentrality(gs.wtd as Graph, { weighted: true }),
  'betweenness/zero/weighted': () => betweennessCentrality(gs.zero as Graph, { weighted: true }),
  'betweenness/ba150': () => betweennessCentrality(ba150),
  'betweenness/ba150w': () => betweennessCentrality(ba150w, { weighted: true }),
  'edge betweenness/karate': () => edgeBetweennessCentrality(gs.karate as Graph),
  'edge betweenness/ties/weighted': () =>
    edgeBetweennessCentrality(gs.ties as Graph, { weighted: true, normalized: false }),
  'edge betweenness/ba150': () => edgeBetweennessCentrality(ba150),
  'shortest path counts/ties': () => shortestPathCounts(gs.ties as Graph, 0),
  'shortest path counts/zero/weighted': () => shortestPathCounts(gs.zero as Graph, 0, { weighted: true }),
  'betweenness/tape/ties': () => tape(betweennessAlgorithm(gs.ties as Graph)),
  'betweenness/tape/wtdd/sampled': () => tape(betweennessAlgorithm(gs.wtdd as Graph, { samples: 3, key: key(4) })),
  'betweenness/states/ba60': () => states(betweennessAlgorithm(gs.ba60 as Graph)),
  'edge betweenness/states/petersen': () => states(edgeBetweennessAlgorithm(gs.petersen as Graph, { sources: [0, 2] })),
  'eccentricity/ba150': () => eccentricity(ba150),
  'eccentricity/wtd': () => measure(() => eccentricity(gs.wtd as Graph)),
  'eccentricity/ba60/weighted': () => eccentricity(gs.ba60 as Graph, { weighted: true }),
  'diameter/ba150': () => [diameter(ba150), radius(ba150), center(ba150), periphery(ba150)],
  'average shortest path length/ba150': () => averageShortestPathLength(ba150),
  'girvan-newman/karate': () => girvanNewman(gs.karate as Graph),
  // Louvain and Leiden
  'louvain/karate': () => louvain(gs.karate as Graph, { key: key(1) }),
  'leiden/karate': () => leiden(gs.karate as Graph, { key: key(1) }),
  'leiden cpm/karate': () => leiden(gs.karate as Graph, { quality: 'cpm', resolution: 0.1, key: key(3) }),
  'louvain/sbm': () => louvain(sbm, { resolution: 2, key: key(2) }),
  'leiden/sbm': () => leiden(sbm, { key: key(1) }),
  'louvain/erd40/unweighted': () => louvain(gs.erd40 as Graph, { weighted: false, key: key(3) }),
  'louvain/ba200': () => louvain(barabasiAlbertGraph(key(21), 200, 3), { key: key(1) }),
  'leiden/ba200': () => leiden(barabasiAlbertGraph(key(21), 200, 3), { key: key(1) }),
  'leiden cpm/ba200': () =>
    leiden(barabasiAlbertGraph(key(21), 200, 3), { quality: 'cpm', resolution: 3, key: key(5) }),
  'louvain/tape/karate': () => tape(louvainAlgorithm(gs.karate as Graph)),
  'leiden/tape/sbm': () => tape(leidenAlgorithm(sbm)),
  'fast moves/sbm/cpm from one community': () => fastMovesFrom(sbm, 'cpm', 6, 'zero'),
  'fast moves/karate/cpm from one community': () => fastMovesFrom(gs.karate as Graph, 'cpm', 2, 'zero'),
  'fast moves/karate/modularity from two': () => fastMovesFrom(gs.karate as Graph, 'modularity', 0.5, 'two'),
  'louvain moves/karate': () => louvainMovesFrom(gs.karate as Graph, 2),
  // Construction
  'graph/duplicates sum': () => graph(duplicates, { duplicates: 'sum' }),
  'graph/directed duplicates': () => graph(duplicates, { directed: true, duplicates: 'max' }),
  'graph/labels and objects': () =>
    graph([
      ['a', 'b'],
      { source: 'b', target: 'c', weight: 2, data: { x: 1 } },
      { source: 'c', target: 'b', data: { y: 2 } },
      ['d', 'e', 3],
    ]),
  'graph/er1500': () => er1500,
  'to undirected/sum': () => toUndirected(graph(duplicates, { directed: true }), { combine: 'sum' }),
  'to undirected/mean': () => toUndirected(graph(duplicates, { directed: true }), { combine: 'mean' }),
  'to directed/er1500': () => toDirected(er1500),
  'reverse/directed duplicates': () => reverse(graph(duplicates, { directed: true })),
  'subgraph/er1500': () =>
    subgraph(
      er1500,
      Array.from({ length: 700 }, (_, i) => 2 * i),
    ),
  'adjacency/loops': () => ({ out: (gs.loops as Graph).out, edges: (gs.loops as Graph).edges }),
  'adjacency/wtdd': () => ({ out: (gs.wtdd as Graph).out, in: (gs.wtdd as Graph).in }),
  'laplacian/negative weights': () =>
    laplacian(
      graph([
        [0, 1, -2],
        [1, 2, -3],
      ]),
    ),
  'laplacian/negative directed': () =>
    laplacian(
      digraph([
        [0, 1, -2],
        [1, 2, -3],
        [2, 0, 1],
      ]),
    ),
  'laplacian/isolated nodes': () => laplacian(graph([[1, 2, 0.5]], { nodes: 6 })),
  'laplacian/directed self-loop': () =>
    laplacian(
      digraph([
        [0, 0, 2],
        [0, 1],
        [1, 0],
      ]),
      { weighted: false },
    ),
  'laplacian/empty': () => laplacian(graph([], { nodes: 0 })),
  'laplacian/er300': () => laplacian(erdosRenyiGraph(key(31), 300, 0.05)),
  // Generators
  'erdos-renyi/30': () => [0, 0.02, 0.3, 1].map((p) => gens(30, p, false)),
  'erdos-renyi/30/directed': () => [0, 0.02, 0.3, 1].map((p) => gens(30, p, true)),
  'erdos-renyi/small n': () => [0, 1, 2, 3, 7].map((n) => gens(n, 0.5, false)),
  'erdos-renyi/500': () => gens(500, 0.02, false),
  'erdos-renyi/120/directed': () => gens(120, 0.3, true),
  'gnm/30': () => [0, 1, 145, 435].map((m) => gnmRandomGraph(key(80), 30, m)),
  'gnm/30/directed': () => [0, 1, 217, 870].map((m) => gnmRandomGraph(key(81), 30, m, { directed: true })),
  'gnm/small n': () => [0, 1, 2, 5].map((n) => gnmRandomGraph(key(82), n, 0)),
  'gnm/500': () => gnmRandomGraph(key(83), 500, 1500),
  'gnm/200/directed': () => gnmRandomGraph(key(84), 200, 3000, { directed: true }),
  'stochastic block model': () =>
    [false, true].flatMap((d) =>
      [false, true].map((s) => stochasticBlockModel(key(70), [4, 6, 5], sbmProbs, { directed: d, selfloops: s })),
    ),
  'stochastic block model/large': () =>
    stochasticBlockModel(
      key(71),
      [150, 200],
      [
        [0.05, 0.01],
        [0.01, 0.04],
      ],
    ),
  'stochastic block model/directed large': () =>
    stochasticBlockModel(
      key(71),
      [150, 200],
      [
        [0.05, 0.01],
        [0.02, 0.04],
      ],
      { directed: true, selfloops: true },
    ),
  'stochastic block model/empty blocks': () => [
    stochasticBlockModel(key(72), [], []),
    stochasticBlockModel(
      key(72),
      [0, 3],
      [
        [0.5, 0.5],
        [0.5, 0.5],
      ],
    ),
  ],
  'random dag': () => [0, 1, 2, 3, 20].map((n) => randomDag(key(80 + n), n, 0.6)),
  'random dag/300': () => randomDag(key(380), 300, 0.1),
}

/** The digest of each case's result, taken from the code before the rewrites. */
const pins: Record<string, string> = {
  'bfs/ba60': '8b25492b5fab7:707',
  'bfs/ba60/three sources': 'db75d4567e4b3:710',
  'bfs/erd40/both': '14e11fd3ef8491:526',
  'bfs/erd40/in': '6184e0b35c56f:524',
  'bfs/path30/depth 2': '180800e10be2c7:305',
  'bfs/path30/depth 0': '1aaab824225af0:293',
  'bfs/loops': '18fa07ac84ca3d:169',
  'bfs/path 2000': '11cade0ffc5eb5:39666',
  'bfs/tape/ba60': '5712204104259:1931',
  'bfs/states/grid56': '1e39d4dbd49577:3314',
  'mis/petersen': '1666c9a00df1a:9',
  'mis/petersen/random': '1acd7f3df19e8c:9',
  'mis/ba60': '16412f95d7b75:101',
  'mis/ba60/random': '310a2b3ca43ff:74',
  'mis/er50/forced': '26151dec2369f:76',
  'mis/erd40': '2ab6396a67cd9:46',
  'mis/loops': 'b9afb61f437cc:13',
  'mis/ba500': 'b6f964c66ed37:988',
  'mis/ba500/random': 'e3f7165c81268:810',
  'mis/er400/forced': 'db4881d8f9ff6:487',
  'mis/path 400': '279883dbba35c:746',
  'mis/tape/ba60': 'd386f80babcef:30225',
  'mis/tape/erd40/random': '10ef47eedaa986:11162',
  'mis/states/karate': 'e88294cd7b871:2994',
  'mis/states/loops/forced': '367f449afb7c5:461',
  'mis/checkpoints/ba70': '10c13b25098f09:8512',
  'colouring/independent-set/ba60': '10d668a086c36:121',
  'closeness/erd40': '18fe0e6b32b741:777',
  'closeness/loops': '6f337179d6020:139',
  'closeness/wtd/weighted': '3b18a7cb5213a:194',
  'closeness/wtdd/weighted': '2cdfc8842f682:106',
  'closeness/ba150': '15cb570a8c1f30:2948',
  'closeness/ba150w': '145fe2768e37d8:2975',
  'betweenness/ba60': '42e4aaf9a464b:1093',
  'betweenness/erd40': '12260ce1ee7462:748',
  'betweenness/ties/endpoints': 'a117804b90085:173',
  'betweenness/wtd/weighted': 'babdcad85d22b:86',
  'betweenness/zero/weighted': 'dbfd41ff236a0:78',
  'betweenness/ba150': '19dabade60152b:3226',
  'betweenness/ba150w': '1be348ee02a3b3:2833',
  'edge betweenness/karate': 'd52b0a96827f0:1617',
  'edge betweenness/ties/weighted': 'b1f25e2d7d5a5:66',
  'edge betweenness/ba150': '1a0b80c9fa8077:9350',
  'shortest path counts/ties': '95a85dd4f7133:130',
  'shortest path counts/zero/weighted': '19f08ae43ca9ad:106',
  'betweenness/tape/ties': 'c070d0dceee:6945',
  'betweenness/tape/wtdd/sampled': '14338d9fc24737:2776',
  'betweenness/states/ba60': '1533efcb592be5:155701',
  'edge betweenness/states/petersen': 'd9992e38fef53:1235',
  'eccentricity/ba150': '1f527f1a69fe4e:334',
  'eccentricity/wtd': '8ce6b2072a67a:61',
  'eccentricity/ba60/weighted': '17f3c012fbb605:154',
  'diameter/ba150': '16d04b3021c3f:81',
  'average shortest path length/ba150': '1a123bbe02937a:17',
  'girvan-newman/karate': 'a18636bffa616:9148',
  'louvain/karate': '6b1a83027a0a4:236',
  'leiden/karate': '177d063c2e6a7:236',
  'leiden cpm/karate': '13351cc751c8e0:236',
  'louvain/sbm': 'c1a018b811ea7:370',
  'leiden/sbm': '1ef88621a282e3:364',
  'louvain/erd40/unweighted': '1e984d5554a3e1:268',
  'louvain/ba200': '785224bbc814c:1176',
  'leiden/ba200': '86fe2201a71b3:1176',
  'leiden cpm/ba200': '1b9097507fd274:1850',
  'louvain/tape/karate': '117aeca8b649f1:2037',
  'leiden/tape/sbm': 'af18949de5286:1882',
  'fast moves/sbm/cpm from one community': 'fb484e9fccde7:305',
  'fast moves/karate/cpm from one community': '14c0f8ce593e9b:169',
  'fast moves/karate/modularity from two': '6f02df5112eda:134',
  'louvain moves/karate': '16c8f54810f087:124',
  'graph/duplicates sum': '13f45fd254f043:717',
  'graph/directed duplicates': '12d8161fb26a76:737',
  'graph/labels and objects': '51ae8331d45c:773',
  'graph/er1500': '106d2da539ca17:444449',
  'to undirected/sum': '1c1179e90aafda:717',
  'to undirected/mean': 'fa153627bdb12:712',
  'to directed/er1500': 'a3c2c63f4081c:641429',
  'reverse/directed duplicates': '15bac9d06fa96b:737',
  'subgraph/er1500': '18fbdea3f3a1c2:100988',
  'adjacency/loops': '1b6bb55ba306c3:472',
  'adjacency/wtdd': '1c67ca88b2e8de:470',
  'laplacian/negative weights': '8fa9156ade1c:143',
  'laplacian/negative directed': '29630c403ade7:143',
  'laplacian/isolated nodes': '14f0267747e3cb:198',
  'laplacian/directed self-loop': '12b989ccc6ee0e:126',
  'laplacian/empty': '1806716f84a6d6:117',
  'laplacian/er300': 'df68cf9b86c03:184926',
  'erdos-renyi/30': '179833347f050e:47555',
  'erdos-renyi/30/directed': 'bdf6079026dc1:70838',
  'erdos-renyi/small n': '98428e86e9f4f:3437',
  'erdos-renyi/500': '1798a02fe12f86:220204',
  'erdos-renyi/120/directed': '19266d5dd1ed61:260086',
  'gnm/30': '1777b7082768fc:46777',
  'gnm/30/directed': '107ffa2f4f02aa:65870',
  'gnm/small n': '13260d64f60ff0:2116',
  'gnm/500': '194dc86bd8592a:137978',
  'gnm/200/directed': '6cfd109d9fd5b:189385',
  'stochastic block model': 'e0f2668faa15f:17118',
  'stochastic block model/large': '183e7d84986be6:151610',
  'stochastic block model/directed large': '1d5d3c6a7d1341:236973',
  'stochastic block model/empty blocks': '1e50e14d4d8c74:1184',
  'random dag': '1e26993fdd5ddf:9777',
  'random dag/300': '1c7f7a4205bc29:288202',
}

describe('graph results, pinned before the speed fixes', () => {
  it.each(Object.keys(cases))('%s', (name) => {
    expect(digest((cases[name] as () => unknown)())).toBe(pins[name])
  })
})
