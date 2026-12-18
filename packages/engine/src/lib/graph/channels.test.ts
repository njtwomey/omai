import { expect, it } from 'vitest'
import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { observedRun } from '../trace/index.ts'
import { betweennessChannels } from './centrality.ts'
import { bronKerboschChannels, greedyColouringChannels, maximalIndependentSetChannels } from './colouring-algorithms.ts'
import { girvanNewmanChannels, multilevelChannels } from './community.ts'
import { biconnectivityChannels, componentSearchChannels } from './component-algorithms.ts'
import { maxFlowChannels, minCostFlowChannels } from './flow-algorithms.ts'
import { blockGrowthChannels, edgeByEdgeChannels, rewiringChannels } from './growth.ts'
import { hopcroftKarpChannels } from './hopcroft-karp.ts'
import * as graph from './index.ts'
import { influenceMaximisationChannels } from './influence.ts'
import { vf2Channels, weisfeilerLehmanChannels } from './isomorphism.ts'
import { yenChannels } from './k-shortest-paths.ts'
import { opinionChannels, voterModelChannels } from './opinion.ts'
import { percolationChannels, sitePercolationChannels } from './percolation.ts'
import { bellmanFordChannels, floydWarshallChannels, pathSearchChannels } from './shortest-paths.ts'
import { spectralEmbeddingChannels } from './spectral.ts'
import { cascadeChannels, networkEpidemicChannels } from './spreading.ts'
import { topologicalSortChannels } from './traversal.ts'
import { walkVisitChannels } from './visit-counts.ts'
import { folkloreWeisfeilerLehmanChannels } from './wl-higher.ts'

const club = () => graph.karateClubGraph()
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

const grid = () => graph.gridGraph(4, 4)
const path = () => graph.pathGraph(5)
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
const pairs = () =>
  graph.graph([
    [0, 3],
    [0, 4],
    [1, 3],
    [2, 5],
  ])
const supply = [-4, 0, 0, 4]
const initial = Array.from({ length: 16 }, (_, i) => (i % 5) / 4)

describeAlgorithmChannels([
  algorithmRow(
    () => graph.folkloreWeisfeilerLehmanAlgorithm([graph.cycleGraph(6), graph.pathGraph(6)]),
    folkloreWeisfeilerLehmanChannels,
    40,
  ),
  algorithmRow(() => graph.walkVisitAlgorithm(club(), 0, { walks: 10, key: key(0) }), walkVisitChannels, 10),
  algorithmRow(() => graph.eigenvectorCentralityAlgorithm(club()), graph.powerChannels, 200),
  algorithmRow(() => graph.katzCentralityAlgorithm(club()), graph.powerChannels, 200),
  algorithmRow(() => graph.pagerankAlgorithm(club()), graph.powerChannels, 200),
  algorithmRow(() => graph.hitsAlgorithm(pipes()), graph.powerChannels, 200),
  algorithmRow(() => graph.bfsAlgorithm(club(), 0), graph.bfsChannels, 100),
  algorithmRow(() => graph.dfsAlgorithm(club()), graph.dfsChannels, 500),
  algorithmRow(() => graph.labelPropagationAlgorithm(club()), graph.labelPropagationChannels, 100),
  algorithmRow(() => graph.kruskalAlgorithm(roads()), graph.spanningTreeChannels, 20),
  algorithmRow(() => graph.primAlgorithm(roads()), graph.spanningTreeChannels, 20),
  algorithmRow(() => graph.boruvkaAlgorithm(roads()), graph.spanningTreeChannels, 20),
  algorithmRow(() => graph.betweennessAlgorithm(path()), betweennessChannels, 30),
  algorithmRow(() => graph.edgeBetweennessAlgorithm(path()), betweennessChannels, 30),
  algorithmRow(() => graph.greedyColouringAlgorithm(club()), greedyColouringChannels, 40),
  algorithmRow(() => graph.maximalIndependentSetAlgorithm(club()), maximalIndependentSetChannels, 40),
  algorithmRow(() => graph.bronKerboschAlgorithm(club()), bronKerboschChannels, 60),
  algorithmRow(() => graph.louvainAlgorithm(club()), multilevelChannels, 30),
  algorithmRow(() => graph.leidenAlgorithm(club()), multilevelChannels, 30),
  algorithmRow(() => graph.girvanNewmanAlgorithm(club()), girvanNewmanChannels, 60),
  algorithmRow(() => graph.tarjanAlgorithm(cycles()), componentSearchChannels, 60),
  algorithmRow(() => graph.kosarajuAlgorithm(cycles()), componentSearchChannels, 60),
  algorithmRow(() => graph.biconnectivityAlgorithm(graph.barbellGraph(3, 1)), biconnectivityChannels, 60),
  algorithmRow(() => graph.maxFlowAlgorithm(pipes(), 0, 3), maxFlowChannels, 30),
  algorithmRow(() => graph.minCostFlowAlgorithm(pipes(), supply), minCostFlowChannels, 30),
  algorithmRow(() => graph.edgeByEdgeAlgorithm(10, 12), edgeByEdgeChannels, 60),
  algorithmRow(() => graph.preferentialAttachmentAlgorithm(12, 2), edgeByEdgeChannels, 60),
  algorithmRow(() => graph.rewiringAlgorithm(10, 4, 0.3), rewiringChannels, 60),
  algorithmRow(() => graph.blockGrowthAlgorithm(8, [1], [[0.5]]), blockGrowthChannels, 60),
  algorithmRow(() => graph.hopcroftKarpAlgorithm(pairs()), hopcroftKarpChannels, 30),
  algorithmRow(
    () => graph.influenceMaximisationAlgorithm(grid(), 2, { samples: 5 }),
    influenceMaximisationChannels,
    30,
  ),
  algorithmRow(() => graph.weisfeilerLehmanAlgorithm(club()), weisfeilerLehmanChannels, 40),
  algorithmRow(() => graph.vf2Algorithm(graph.cycleGraph(4), graph.cycleGraph(4)), vf2Channels, 60),
  algorithmRow(() => graph.yenAlgorithm(graph.cycleGraph(5), 0, 2, 2), yenChannels, 30),
  algorithmRow(() => graph.voterModelAlgorithm(graph.completeGraph(6), { initial: 0.5 }), voterModelChannels, 60),
  algorithmRow(() => graph.degrootAlgorithm(grid(), initial, { selfWeight: 0.5 }), opinionChannels, 60, [
    () => graph.degrootAlgorithm(graph.completeGraph(4), [0, 1, 2, 3], { tolerance: 0.01 }),
  ]),
  algorithmRow(() => graph.boundedConfidenceAlgorithm(grid(), initial, 1), opinionChannels, 60, [
    () => graph.boundedConfidenceAlgorithm(graph.completeGraph(4), [0, 1, 2, 3], 4, 0.01),
  ]),
  algorithmRow(() => graph.percolationAlgorithm(grid(), { mode: 'bond' }), percolationChannels, 60),
  algorithmRow(() => graph.sitePercolationAlgorithm(4), sitePercolationChannels, 60),
  algorithmRow(() => graph.bondPercolationAlgorithm(4), sitePercolationChannels, 60),
  algorithmRow(() => graph.dijkstraAlgorithm(roads(), 0), pathSearchChannels, 30),
  algorithmRow(() => graph.aStarAlgorithm(grid(), 0, 15), pathSearchChannels, 30),
  algorithmRow(() => graph.bellmanFordAlgorithm(pipes(), 0), bellmanFordChannels, 30),
  algorithmRow(() => graph.floydWarshallAlgorithm(roads()), floydWarshallChannels, 30),
  algorithmRow(() => graph.spectralEmbeddingAlgorithm(club(), 2), spectralEmbeddingChannels, 60),
  algorithmRow(() => graph.networkEpidemicAlgorithm(grid(), { beta: 1, gamma: 0.5 }), networkEpidemicChannels, 60),
  algorithmRow(() => graph.independentCascadeAlgorithm(path(), [0], 0.9), cascadeChannels, 30),
  algorithmRow(() => graph.linearThresholdAlgorithm(path(), [0], { threshold: 0.5 }), cascadeChannels, 30),
  algorithmRow(() => graph.topologicalSortAlgorithm(acyclic()), topologicalSortChannels, 30),
])

it('the typed channels of a run hold what its state ends with', () => {
  const g = club()
  const rank = observedRun(graph.pagerankAlgorithm(g), graph.powerChannels, { x: true }, { maxSteps: 200 })
  expect(Array.from(rank.observed.x.values.at(-1)?.data ?? [])).toEqual(Array.from(rank.state.x))
  const search = observedRun(graph.bfsAlgorithm(g, 0), graph.bfsChannels, { layer: true }, { maxSteps: 100 })
  expect(search.observed.layer.values.flatMap((l) => l.nodes)).toEqual(search.state.order)
  const tree = observedRun(graph.primAlgorithm(roads()), graph.spanningTreeChannels, 'all', { maxSteps: 20 })
  expect(Array.from(tree.observed['mst/chosen'].values.at(-1)?.data ?? [])).toEqual(tree.state.chosen)
})
