import { expect, it } from 'vitest'
import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { observedRun } from '../trace/index.ts'
import * as graph from './index.ts'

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

describeAlgorithmChannels([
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
