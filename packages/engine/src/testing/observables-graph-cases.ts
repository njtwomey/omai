/**
 * The table of the observability test of graph: one row per indexed algorithm, and one for each function that runs one
 * of them in a single call. The graphs are the karate club, small grids, paths and bipartite graphs, a four-node flow
 * network and a block model of eight communities (where Leiden runs enough levels for its random steps to show); the failures are numbers that are not finite where the graph itself cannot hold one (a start vector, initial
 * opinions), a negative cycle and a cycle where an order is asked for. Not part of the public API: `lib/graph/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as graph from '../lib/graph/index.ts'
import { key } from '../lib/random/index.ts'
import { add, eye, full, mul, toFlat } from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, pathCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const club = () => graph.karateClubGraph()
// Eight communities of 30 nodes, edges four times likelier inside one than across.
const blocks = () =>
  graph.stochasticBlockModel(key(3), toFlat(full([8], 30)), add(full([8, 8], 0.03), mul(eye(8), 0.09)))
const grid = () => graph.gridGraph(4, 4)
const path = () => graph.pathGraph(5)
const roads = () =>
  graph.graph([
    [0, 1, 4],
    [0, 2, 1],
    [1, 2, 2],
    [1, 3, 5],
    [2, 3, 8],
  ])
const pipes = () =>
  graph.digraph([
    [0, 1, 3],
    [0, 2, 2],
    [1, 2, 1],
    [1, 3, 2],
    [2, 3, 3],
  ])
const acyclic = () =>
  graph.digraph([
    [2, 0],
    [1, 0],
    [2, 1],
    [0, 3],
  ])
const cycles = () =>
  graph.digraph([
    [0, 1],
    [1, 0],
    [1, 2],
    [2, 3],
    [3, 2],
  ])
// A directed cycle of negative length.
const losing = () =>
  graph.digraph([
    [0, 1, 1],
    [1, 2, -2],
    [2, 0, -1],
  ])
const pairs = () =>
  graph.graph([
    [0, 3],
    [0, 4],
    [1, 3],
    [2, 5],
  ])
const supply = [-4, 0, 0, 4]
const initial = Array.from({ length: 16 }, (_, i) => (i % 5) / 4)
const unknown = initial.map((x, i) => (i === 3 ? Number.NaN : x))

const finite = {
  'R3.objective': 'a finite procedure: it descends no objective',
  'R3.stop': 'it ends when its work list is done',
}
const power = { 'R3.objective': 'a power iteration: it descends no objective' }

const algorithms: ObservableCase[] = [
  solverCase('aStarAlgorithm', () => graph.aStarAlgorithm(grid(), 0, 15), { skip: finite }),
  solverCase('bellmanFordAlgorithm', () => graph.bellmanFordAlgorithm(pipes(), 0), {
    skip: finite,
    failure: failureFixture(() => graph.bellmanFordAlgorithm(losing(), 0)),
  }),
  solverCase('betweennessAlgorithm', () => graph.betweennessAlgorithm(path()), { skip: finite }),
  solverCase('bfsAlgorithm', () => graph.bfsAlgorithm(grid(), 0), { skip: finite }),
  solverCase('biconnectivityAlgorithm', () => graph.biconnectivityAlgorithm(graph.barbellGraph(3, 1)), {
    steps: 100,
    skip: finite,
  }),
  simulationCase('blockGrowthAlgorithm', () => graph.blockGrowthAlgorithm(8, [1], [[0.5]]), {
    randomSteps: true,
    steps: 100,
  }),
  simulationCase('bondPercolationAlgorithm', () => graph.bondPercolationAlgorithm(4), { startOnly: true, steps: 100 }),
  solverCase('boruvkaAlgorithm', () => graph.boruvkaAlgorithm(roads()), { skip: finite }),
  simulationCase('boundedConfidenceAlgorithm', () => graph.boundedConfidenceAlgorithm(grid(), initial, 1), {
    steps: 1000,
    failure: failureFixture(() => graph.boundedConfidenceAlgorithm(grid(), unknown, 1)),
  }),
  solverCase('bronKerboschAlgorithm', () => graph.bronKerboschAlgorithm(club()), { steps: 500, skip: finite }),
  simulationCase('degrootAlgorithm', () => graph.degrootAlgorithm(grid(), initial, { selfWeight: 0.5 }), {
    steps: 1000,
    failure: failureFixture(() => graph.degrootAlgorithm(grid(), unknown)),
  }),
  solverCase('dfsAlgorithm', () => graph.dfsAlgorithm(grid(), 0), { steps: 100, skip: finite }),
  solverCase('dijkstraAlgorithm', () => graph.dijkstraAlgorithm(roads(), 0), { skip: finite }),
  solverCase('edgeBetweennessAlgorithm', () => graph.edgeBetweennessAlgorithm(path()), { skip: finite }),
  simulationCase('edgeByEdgeAlgorithm', () => graph.edgeByEdgeAlgorithm(10, 12), { startOnly: true, steps: 100 }),
  solverCase('eigenvectorCentralityAlgorithm', () => graph.eigenvectorCentralityAlgorithm(club()), {
    steps: 200,
    skip: power,
    failure: failureFixture(() => graph.eigenvectorCentralityAlgorithm(path(), { start: [1, Number.NaN, 1, 1, 1] })),
  }),
  solverCase('floydWarshallAlgorithm', () => graph.floydWarshallAlgorithm(roads()), {
    skip: finite,
    failure: failureFixture(() => graph.floydWarshallAlgorithm(losing())),
  }),
  solverCase('girvanNewmanAlgorithm', () => graph.girvanNewmanAlgorithm(club()), { steps: 100, skip: finite }),
  solverCase('greedyColouringAlgorithm', () => graph.greedyColouringAlgorithm(club()), { steps: 40, skip: finite }),
  solverCase('hitsAlgorithm', () => graph.hitsAlgorithm(pipes()), {
    steps: 200,
    skip: power,
    failure: failureFixture(() => graph.hitsAlgorithm(pipes(), { start: [1, Number.NaN, 1, 1] })),
  }),
  solverCase('hopcroftKarpAlgorithm', () => graph.hopcroftKarpAlgorithm(pairs()), { skip: finite }),
  simulationCase('independentCascadeAlgorithm', () => graph.independentCascadeAlgorithm(path(), [0], 0.9), {
    randomSteps: true,
  }),
  solverCase('influenceMaximisationAlgorithm', () => graph.influenceMaximisationAlgorithm(grid(), 2, { samples: 5 }), {
    startOnly: true,
    skip: { 'R3.stop': 'it ends when it has chosen k seeds' },
  }),
  solverCase('katzCentralityAlgorithm', () => graph.katzCentralityAlgorithm(club()), {
    steps: 200,
    skip: power,
    failure: failureFixture(() => graph.katzCentralityAlgorithm(club(), { alpha: 1e300 })),
  }),
  solverCase('kosarajuAlgorithm', () => graph.kosarajuAlgorithm(cycles()), { steps: 60, skip: finite }),
  solverCase('kruskalAlgorithm', () => graph.kruskalAlgorithm(roads()), { skip: finite }),
  solverCase('leidenAlgorithm', () => graph.leidenAlgorithm(blocks()), {
    randomSteps: true,
    skip: { 'R3.stop': 'it stops when no node moves' },
  }),
  simulationCase('linearThresholdAlgorithm', () => graph.linearThresholdAlgorithm(path(), [0], { threshold: 0.5 })),
  solverCase('louvainAlgorithm', () => graph.louvainAlgorithm(club()), {
    startOnly: true,
    skip: { 'R3.stop': 'it stops when no node moves' },
  }),
  solverCase('maxFlowAlgorithm', () => graph.maxFlowAlgorithm(pipes(), 0, 3), { skip: finite }),
  solverCase('maximalIndependentSetAlgorithm', () => graph.maximalIndependentSetAlgorithm(club()), {
    steps: 40,
    skip: finite,
  }),
  solverCase('minCostFlowAlgorithm', () => graph.minCostFlowAlgorithm(pipes(), supply), { skip: finite }),
  simulationCase('networkEpidemicAlgorithm', () => graph.networkEpidemicAlgorithm(grid(), { beta: 1, gamma: 0.5 }), {
    randomSteps: true,
    steps: 100,
  }),
  solverCase('pagerankAlgorithm', () => graph.pagerankAlgorithm(club()), {
    steps: 200,
    skip: power,
    failure: failureFixture(() => graph.pagerankAlgorithm(path(), { start: [1, Number.NaN, 1, 1, 1] })),
  }),
  simulationCase('walkVisitAlgorithm', () => graph.walkVisitAlgorithm(club(), 0, { walks: 100, restart: 0.2 }), {
    steps: 100,
  }),
  simulationCase('percolationAlgorithm', () => graph.percolationAlgorithm(grid(), { mode: 'bond' }), {
    startOnly: true,
    steps: 100,
  }),
  simulationCase('preferentialAttachmentAlgorithm', () => graph.preferentialAttachmentAlgorithm(12, 2), {
    randomSteps: true,
    steps: 100,
  }),
  solverCase('primAlgorithm', () => graph.primAlgorithm(roads()), { skip: finite }),
  simulationCase('rewiringAlgorithm', () => graph.rewiringAlgorithm(10, 4, 0.3), { randomSteps: true, steps: 100 }),
  simulationCase('sitePercolationAlgorithm', () => graph.sitePercolationAlgorithm(4), { startOnly: true, steps: 100 }),
  solverCase('spectralEmbeddingAlgorithm', () => graph.spectralEmbeddingAlgorithm(club(), 2), {
    startOnly: true,
    steps: 300,
    skip: { 'R3.objective': 'a subspace iteration: it descends no objective' },
  }),
  solverCase('tarjanAlgorithm', () => graph.tarjanAlgorithm(cycles()), { steps: 60, skip: finite }),
  solverCase('topologicalSortAlgorithm', () => graph.topologicalSortAlgorithm(acyclic()), {
    skip: finite,
    failure: failureFixture(() => graph.topologicalSortAlgorithm(cycles())),
  }),
  solverCase('vf2Algorithm', () => graph.vf2Algorithm(graph.cycleGraph(4), graph.cycleGraph(4)), {
    steps: 1000,
    skip: finite,
  }),
  simulationCase('voterModelAlgorithm', () => graph.voterModelAlgorithm(graph.completeGraph(6), { initial: 0.5 }), {
    randomSteps: true,
    steps: 1000,
  }),
  solverCase(
    'folkloreWeisfeilerLehmanAlgorithm',
    () => graph.folkloreWeisfeilerLehmanAlgorithm([graph.cycleGraph(6), graph.pathGraph(6)]),
    { steps: 40, skip: finite },
  ),
  solverCase('weisfeilerLehmanAlgorithm', () => graph.weisfeilerLehmanAlgorithm(club()), {
    steps: 40,
    skip: finite,
  }),
  solverCase('yenAlgorithm', () => graph.yenAlgorithm(graph.cycleGraph(5), 0, 2, 2), { skip: finite }),
]

const calls: ObservableCase[] = [
  pathCase('minimumSpanningTree', (tracer, policy) => graph.minimumSpanningTree(roads(), { tracer, policy })),
  pathCase('iterativeSpectralEmbedding', (tracer, policy) =>
    graph.iterativeSpectralEmbedding(club(), 2, { tracer, policy }),
  ),
  pathCase('louvain', (tracer, policy) => graph.louvain(club(), { tracer, policy })),
  pathCase('leiden', (tracer, policy) => graph.leiden(club(), { tracer, policy })),
  pathCase('labelPropagation', (tracer, policy) => graph.labelPropagation(club(), { tracer, policy })),
  pathCase('girvanNewman', (tracer, policy) => graph.girvanNewman(club(), { levels: 2, tracer, policy })),
  pathCase('maxFlow', (tracer, policy) => graph.maxFlow(pipes(), 0, 3, { tracer, policy })),
  pathCase('minCut', (tracer, policy) => graph.minCut(pipes(), 0, 3, { tracer, policy })),
  pathCase('minCostFlow', (tracer, policy) => graph.minCostFlow(pipes(), supply, { tracer, policy })),
  pathCase('maxFlowMinCost', (tracer, policy) => graph.maxFlowMinCost(pipes(), 0, 3, { tracer, policy })),
  pathCase('bipartiteMatching', (tracer, policy) => graph.bipartiteMatching(pairs(), { tracer, policy })),
  pathCase('betweennessCentrality', (tracer, policy) => graph.betweennessCentrality(path(), { tracer, policy })),
  pathCase('edgeBetweennessCentrality', (tracer, policy) =>
    graph.edgeBetweennessCentrality(path(), { tracer, policy }),
  ),
  pathCase('pagerank', (tracer, policy) => graph.pagerank(club(), { tracer, policy })),
  pathCase('katzCentrality', (tracer, policy) => graph.katzCentrality(club(), { tracer, policy })),
  pathCase('eigenvectorCentrality', (tracer, policy) => graph.eigenvectorCentrality(club(), { tracer, policy })),
  pathCase('hits', (tracer, policy) => graph.hits(pipes(), { tracer, policy })),
  pathCase('greedyColouring', (tracer, policy) => graph.greedyColouring(club(), { tracer, policy })),
  pathCase('maximalIndependentSet', (tracer, policy) => graph.maximalIndependentSet(club(), { tracer, policy })),
  pathCase('maximalCliques', (tracer, policy) => graph.maximalCliques(club(), { tracer, policy })),
  pathCase('weisfeilerLehman', (tracer, policy) => graph.weisfeilerLehman(club(), { tracer, policy })),
  pathCase('subgraphIsomorphisms', (tracer, policy) =>
    graph.subgraphIsomorphisms(graph.cycleGraph(4), graph.cycleGraph(4), { tracer, policy }),
  ),
  pathCase('stronglyConnectedComponents', (tracer, policy) =>
    graph.stronglyConnectedComponents(cycles(), { tracer, policy }),
  ),
  pathCase('articulationPoints', (tracer, policy) =>
    graph.articulationPoints(graph.barbellGraph(3, 1), { tracer, policy }),
  ),
  pathCase('bridges', (tracer, policy) => graph.bridges(graph.barbellGraph(3, 1), { tracer, policy })),
  pathCase('biconnectedComponents', (tracer, policy) =>
    graph.biconnectedComponents(graph.barbellGraph(3, 1), { tracer, policy }),
  ),
  pathCase('dijkstra', (tracer, policy) => graph.dijkstra(roads(), 0, { tracer, policy })),
  pathCase('bellmanFord', (tracer, policy) => graph.bellmanFord(pipes(), 0, { tracer, policy })),
  pathCase('aStar', (tracer, policy) => graph.aStar(grid(), 0, 15, { tracer, policy })),
  pathCase('floydWarshall', (tracer, policy) => graph.floydWarshall(roads(), { tracer, policy })),
  pathCase('kShortestPaths', (tracer, policy) =>
    graph.kShortestPaths(graph.cycleGraph(5), 0, 2, 2, { tracer, policy }),
  ),
  pathCase('percolationSweep', (tracer, policy) => graph.percolationSweep(grid(), key(0), { tracer, policy })),
  pathCase('bfs', (tracer, policy) => graph.bfs(grid(), 0, { tracer, policy })),
  pathCase('dfs', (tracer, policy) => graph.dfs(grid(), 0, { tracer, policy })),
  pathCase('topologicalSort', (tracer, policy) => graph.topologicalSort(acyclic(), { tracer, policy })),
]

/** One case per indexed algorithm of graph, and one per function that runs one in a single call. */
export const cases: readonly ObservableCase[] = [...algorithms, ...calls]

/** Indexed entries of graph without a case, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
