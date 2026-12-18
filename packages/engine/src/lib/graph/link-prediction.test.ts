import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import { completeGraph, cycleGraph, karateClubGraph } from './generators.ts'
import { digraph, hasEdge } from './graph.ts'
import { linkExamples, linkPredictionScores, splitEdges } from './link-prediction.ts'

describe('linkPredictionScores', () => {
  // NetworkX 3.x on karate_club_graph(): common_neighbors, jaccard_coefficient, adamic_adar_index,
  // resource_allocation_index and preferential_attachment of these pairs.
  const pairs = [
    [0, 33],
    [5, 16],
    [2, 8],
    [23, 25],
    [11, 12],
    [0, 9],
  ] as const
  const g = karateClubGraph()
  it('match NetworkX on the karate club', () => {
    const close = (xs: readonly number[]) => xs.map((v) => expect.closeTo(v, 12))
    expect(linkPredictionScores(g, pairs).scores).toEqual([4, 1, 2, 0, 1, 1])
    expect(linkPredictionScores(g, pairs, { kind: 'jaccard' }).scores).toEqual(
      close([0.13793103448275862, 0.2, 0.15384615384615385, 0, 0.5, 0.058823529411764705]),
    )
    // The last pair shares one neighbour of degree 10: 1 / log(10) = log10(e).
    expect(linkPredictionScores(g, pairs, { kind: 'adamic-adar' }).scores).toEqual(
      close([2.7110197222973085, 0.7213475204444817, 0.7631033646040855, 0, 0.36067376022224085, Math.LOG10E]),
    )
    expect(linkPredictionScores(g, pairs, { kind: 'resource-allocation' }).scores).toEqual(
      close([0.9, 0.25, 0.14583333333333331, 0, 0.0625, 0.1]),
    )
    expect(linkPredictionScores(g, pairs, { kind: 'preferential-attachment' }).scores).toEqual([272, 8, 50, 15, 2, 32])
    // By default every non-edge is scored (NetworkX's non_edges: 483 pairs).
    expect(linkPredictionScores(g).pairs.length).toBe(483)
    expect(() => linkPredictionScores(digraph([[0, 1]]))).toThrow(/undirected/)
  })
})

describe('splitEdges with a validation part', () => {
  const g = karateClubGraph()

  it('keeps the test part, and holds validation edges and non-edges apart from it', () => {
    const without = splitEdges(key(5), g, 0.2)
    const split = splitEdges(key(5), g, 0.2, 0.2)
    expect(split.testPositive).toEqual(without.testPositive)
    expect(split.testNegative).toEqual(without.testNegative)
    expect(without.validationPositive).toEqual([])
    const codes = (pairs: readonly (readonly [number, number])[]) => pairs.map(([u, v]) => `${u}-${v}`)
    const trained = codes(split.train.edges.map((e) => [e.source, e.target] as [number, number]))
    const held = [...codes(split.testPositive), ...codes(split.validationPositive)]
    const negatives = [...codes(split.testNegative), ...codes(split.validationNegative)]
    // Every edge is in exactly one part, and no negative is an edge or repeats.
    expect(new Set([...trained, ...held]).size).toBe(g.edges.length)
    expect(trained.length + held.length).toBe(g.edges.length)
    expect(new Set(negatives).size).toBe(negatives.length)
    for (const [u, v] of [...split.testNegative, ...split.validationNegative]) expect(hasEdge(g, u, v)).toBe(false)
    expect(split.validationPositive.length).toBe(split.validationNegative.length)
    expect(() => splitEdges(key(0), g, 0.6, 0.4)).toThrow(/fractions/)
  })

  it('lays the pairs out as a dataset, edges first', () => {
    const data = linkExamples([[0, 1]], [[0, 2]])
    expect(toArray(data.x)).toEqual([
      [0, 1],
      [0, 2],
    ])
    expect(toArray(data.y)).toEqual([1, 0])
  })
})

describe('splitEdges', () => {
  it('holds out a share of the edges and as many non-edges, reproducibly', () => {
    const g = karateClubGraph()
    const split = splitEdges(key(3), g, 0.25)
    expect(split.testPositive.length).toBe(19)
    expect(split.testNegative.length).toBe(19)
    expect(split.train.edges.length).toBe(78 - 19)
    expect(split.train.n).toBe(34)
    for (const [u, v] of split.testPositive) {
      expect(hasEdge(g, u, v)).toBe(true)
      expect(hasEdge(split.train, u, v)).toBe(false)
    }
    for (const [u, v] of split.testNegative) expect(hasEdge(g, u, v)).toBe(false)
    expect(new Set(split.testNegative.map(([u, v]) => u * 34 + v)).size).toBe(19)
    expect(splitEdges(key(3), g, 0.25)).toEqual(split)
    expect(splitEdges(key(0), cycleGraph(5), 0).testPositive).toEqual([])
    expect(() => splitEdges(key(0), completeGraph(4), 0.5)).toThrow(/non-edges/)
  })
})
