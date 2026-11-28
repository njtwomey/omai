import { describe, expect, it } from 'vitest'
import { cycleGraph, pathGraph } from './generators.ts'
import { graph } from './graph.ts'
import { weisfeilerLehmanJoint, wlHash } from './isomorphism.ts'

const twoTriangles = graph([
  [0, 1],
  [1, 2],
  [2, 0],
  [3, 4],
  [4, 5],
  [5, 3],
])
const triangleAndPath = graph([
  [0, 1],
  [1, 2],
  [2, 0],
  [3, 4],
  [4, 5],
])
// Two fused hexagons (decalin) and two pentagons joined by a bridge (bicyclopentyl): same degrees, not isomorphic.
const decalin = graph([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 0],
  [0, 6],
  [6, 7],
  [7, 8],
  [8, 9],
  [9, 5],
])
const bicyclopentyl = graph([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 0],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [8, 9],
  [9, 5],
])

describe('weisfeilerLehmanJoint', () => {
  it('tells apart exactly the pairs NetworkX weisfeiler_lehman_graph_hash tells apart', () => {
    // NetworkX 3.x: the hashes of C6 and two triangles, and of decalin and bicyclopentyl, agree for 1 to 5 iterations;
    // those of P6 and a triangle with a path, and of C6 and P6, differ.
    const wl = weisfeilerLehmanJoint([cycleGraph(6), twoTriangles, pathGraph(6), triangleAndPath])
    expect(wl.distinguishedAt[0]?.[1]).toBe(-1)
    // P6 and C6 differ in their degrees (round 1); P6 and the triangle with a path share their degrees and differ in
    // their neighbours' degrees (round 2).
    expect(wl.distinguishedAt[0]?.[2]).toBe(1)
    expect(wl.distinguishedAt[2]?.[3]).toBe(2)
    expect(wl.stable).toBe(true)
    const rings = weisfeilerLehmanJoint([decalin, bicyclopentyl])
    expect(rings.distinguishedAt).toEqual([
      [-1, -1],
      [-1, -1],
    ])
    expect(wlHash(decalin, { iterations: 5 })).toBe(wlHash(bicyclopentyl, { iterations: 5 }))
  })

  it('numbers colours canonically: the same graph gives the same colours wherever it stands', () => {
    const a = weisfeilerLehmanJoint([pathGraph(4), cycleGraph(5)])
    const b = weisfeilerLehmanJoint([cycleGraph(5), pathGraph(4)])
    expect(a.colours.map((round) => round[0])).toEqual(b.colours.map((round) => round[1]))
    expect(a.histograms.map((round) => round[0])).toEqual(b.histograms.map((round) => round[1]))
    // Round 1 of a path: the ends (one neighbour) come before the inner nodes, and the 5-cycle's nodes share theirs.
    expect(a.colours[1]).toEqual([
      [0, 1, 1, 0],
      [1, 1, 1, 1, 1],
    ])
    expect(a.classes[0]).toBe(1)
  })

  it('starts from given labels and runs a fixed number of rounds', () => {
    const labelled = weisfeilerLehmanJoint([pathGraph(3), pathGraph(3)], {
      nodeLabels: [
        ['a', 'b', 'a'],
        ['b', 'a', 'a'],
      ],
      rounds: 2,
    })
    expect(labelled.colours[0]).toEqual([
      [0, 1, 0],
      [1, 0, 0],
    ])
    expect(labelled.colours.length).toBe(3)
    expect(labelled.distinguishedAt[0]?.[1]).toBe(1)
  })
})
