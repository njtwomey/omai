import { describe, expect, it } from 'vitest'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { batchGraphs, stackGraphs } from './graph-batch.ts'
import { graphRecord } from './schema/graph.ts'

const edge = graphRecord([[0, 1]], { edgeWeights: [2] })
const path = graphRecord([
  [0, 1],
  [1, 2],
])

describe('stackGraphs', () => {
  it('pads to the largest graph, marks the nodes and mirrors undirected edges', () => {
    const x = stackGraphs([edge, path])
    expect(x.shape).toEqual([2, 3, 4])
    expect(toArray(x)).toEqual([
      [
        [0, 2, 0, 1],
        [2, 0, 0, 1],
        [0, 0, 0, 0],
      ],
      [
        [0, 1, 0, 1],
        [1, 0, 1, 1],
        [0, 1, 0, 1],
      ],
    ])
  })

  it('puts node features after the mark, and keeps a directed edge one way and a self loop once', () => {
    const g = graphRecord(
      [
        [0, 1],
        [1, 1],
      ],
      {
        directed: true,
        nodeFeatures: [
          [3, 4],
          [5, 6],
        ],
      },
    )
    expect(toArray(stackGraphs([g]))).toEqual([
      [
        [0, 1, 1, 3, 4],
        [0, 1, 1, 5, 6],
      ],
    ])
    const loop = graphRecord([[0, 0]])
    expect(toArray(stackGraphs([loop]))).toEqual([[[1, 1]]])
  })

  it('refuses too few places and features of different widths', () => {
    expect(() => stackGraphs([path], { nodes: 2 })).toThrow(/places/)
    expect(() => stackGraphs([path, graphRecord([[0, 1]], { nodeFeatures: [[1], [2]] })])).toThrow(/same width/)
  })
})

describe('batchGraphs', () => {
  it('numbers the nodes of the union one after another, with no edge between graphs', () => {
    const b = batchGraphs(stackGraphs([edge, path]))
    expect(toFlat(b.batch)).toEqual([0, 0, 1, 1, 1])
    expect(toFlat(b.counts)).toEqual([2, 3])
    expect(toFlat(b.index)).toEqual([0, 1, 3, 4, 5])
    expect(toArray(b.edgeIndex)).toEqual([
      [0, 1, 2, 3, 3, 4],
      [1, 0, 3, 2, 4, 3],
    ])
    expect(toFlat(b.edgeWeight)).toEqual([2, 2, 1, 1, 1, 1])
    expect(b.features).toBeUndefined()
  })

  it('reads plain adjacency matrices as graphs whose every place is a node', () => {
    const b = batchGraphs([
      [
        [0, 1],
        [1, 0],
      ],
      [
        [0, 0],
        [0, 0],
      ],
    ])
    expect(toFlat(b.counts)).toEqual([2, 2])
    expect(toArray(b.edgeIndex)).toEqual([
      [0, 1],
      [1, 0],
    ])
  })

  it('gives the features of the nodes there are, and refuses an edge into the padding', () => {
    const b = batchGraphs(stackGraphs([graphRecord([], { nNodes: 1, nodeFeatures: [[7]] })], { nodes: 3 }))
    expect(toArray(b.features as Tensor)).toEqual([[7]])
    expect(b.edgeIndex.shape).toEqual([2, 0])
    expect(() =>
      batchGraphs([
        [0, 1],
        [1, 0],
      ]),
    ).toThrow(/expected graphs/)
    // Width n + 1: the last column marks the nodes, here only the first, so the edge to the second goes nowhere.
    expect(() =>
      batchGraphs([
        [
          [0, 1, 1],
          [1, 0, 0],
        ],
      ]),
    ).toThrow(/padding/)
  })
})
