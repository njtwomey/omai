import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { balancedTree, floydWarshall, pathGraph, rootTree } from '../graph/index.ts'
import { lorentzInner, poincareDistance, poincareToLorentz } from '../numerics/geometry/index.ts'
import { key } from '../random/index.ts'
import { item, toArray, toFlat } from '../tensor/index.ts'
import {
  embeddingDistortion,
  pairwiseDistances,
  poincareEmbedding,
  reconstructionScores,
  sarkarEmbedding,
  transitiveClosure,
} from './hyperbolic.ts'

const at = (x: readonly (readonly number[])[], i: number, j: number): number => x[i]?.[j] ?? Number.NaN

describe('pairwiseDistances', () => {
  it('is 2 artanh of the radius from the origin on the ball, and the same in the Lorentz model', () => {
    const d = toArray(
      pairwiseDistances([
        [0, 0],
        [0.6, 0],
        [0, -0.3],
      ]),
    ) as number[][]
    expect(at(d, 0, 1)).toBeCloseTo(Math.log(4), 6)
    expect(at(d, 0, 2)).toBeCloseTo(2 * Math.atanh(0.3), 6)
    const onSheet = poincareToLorentz([
      [0, 0],
      [0.6, 0],
      [0, -0.3],
    ])
    const viaLorentz = toArray(pairwiseDistances(onSheet, 'lorentz')) as number[][]
    for (const [i, j] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ] as const)
      expect(at(viaLorentz, i, j)).toBeCloseTo(at(d, i, j), 6)
  })

  it('is the Euclidean distance when asked', () => {
    const d = toArray(
      pairwiseDistances(
        [
          [0, 0],
          [3, 4],
        ],
        'euclidean',
      ),
    ) as number[][]
    expect(at(d, 0, 1)).toBeCloseTo(5, 12)
  })
})

describe('sarkarEmbedding', () => {
  it('gives every edge hyperbolic length tau, for several taus and a branching tree', () => {
    const tree = rootTree(balancedTree(3, 3), 0)
    for (const tau of [0.5, 1, 2]) {
      const z = sarkarEmbedding(tree, { tau })
      for (const v of tree.order) {
        const p = tree.parent[v] ?? -1
        if (p < 0) continue
        const rows = toArray(z) as number[][]
        expect(item(poincareDistance(rows[p] as number[], rows[v] as number[]))).toBeCloseTo(tau, 5)
      }
    }
  })

  it('spreads the children of the root evenly: siblings are at the distance the hyperbolic law of cosines gives', () => {
    // Three children at distance tau from the origin, 120 degrees apart: cosh d = cosh^2 tau - sinh^2 tau cos(2 pi / 3).
    const tau = 1.3
    const z = toArray(sarkarEmbedding(rootTree(balancedTree(3, 1), 0), { tau })) as number[][]
    const expected = Math.acosh(Math.cosh(tau) ** 2 - Math.sinh(tau) ** 2 * Math.cos((2 * Math.PI) / 3))
    expect(item(poincareDistance(z[1] as number[], z[2] as number[]))).toBeCloseTo(expected, 5)
    expect(item(poincareDistance(z[2] as number[], z[3] as number[]))).toBeCloseTo(expected, 5)
  })

  it('lays a path on one geodesic: the distance from the root is the number of edges times tau', () => {
    const z = toArray(sarkarEmbedding(rootTree(pathGraph(6), 0), { tau: 0.8 })) as number[][]
    for (let k = 1; k < 6; k++)
      expect(item(poincareDistance(z[0] as number[], z[k] as number[]))).toBeCloseTo(0.8 * k, 5)
  })

  it('keeps every point inside the unit disc', () => {
    const z = toArray(sarkarEmbedding(rootTree(balancedTree(2, 5), 0), { tau: 1 })) as number[][]
    for (const p of z) expect(Math.hypot(...p)).toBeLessThan(1)
  })

  it('distorts the tree less as tau grows (Sarkar: the distortion tends to 1 + epsilon)', () => {
    const g = balancedTree(2, 4)
    const tree = rootTree(g, 0)
    const distances = floydWarshall(g).distance
    const small = embeddingDistortion(distances, sarkarEmbedding(tree, { tau: 0.5 }))
    const large = embeddingDistortion(distances, sarkarEmbedding(tree, { tau: 4 }))
    expect(large.average).toBeLessThan(small.average)
    expect(large.average).toBeLessThan(0.1)
  })

  it('stays distorted by about 1 at a large tau, where the points are within 1e-12 of the boundary (the distance keeps its logarithm)', () => {
    const g = balancedTree(2, 3)
    const tree = rootTree(g, 0)
    const distances = floydWarshall(g).distance
    // Every graph distance is tau times a number of edges, and Sarkar's points keep the ratio to it near 1 (the worst case
    // is the siblings, 2 tau less a little): they are doubles, whose gap to the boundary is 1e-13 at tau 10 and about
    // 1e-15 at tau 12, where the floor of 1e-15 on the denominator once gave distances under 0.01.
    for (const [tau, bound] of [
      [6, 1.05],
      [10, 1.03],
      [12, 1.05],
    ] as const) {
      const r = embeddingDistortion(distances, sarkarEmbedding(tree, { tau }))
      expect(r.worst).toBeGreaterThan(1)
      expect(r.worst).toBeLessThan(bound)
      expect(r.average).toBeLessThan(0.05)
    }
  })

  it('rejects a non-positive tau', () => {
    expect(() => sarkarEmbedding(rootTree(pathGraph(3), 0), { tau: 0 })).toThrow(/tau/)
  })
})

describe('embeddingDistortion', () => {
  it('is zero for an isometry up to scale, and has the closed form for points on a line', () => {
    expect(
      embeddingDistortion(
        [
          [0, 1, 2],
          [1, 0, 1],
          [2, 1, 0],
        ],
        [[0], [3], [6]],
        'euclidean',
      ),
    ).toEqual({ average: 0, worst: 1 })
    // Points 0, 1, 3 against graph distances 1, 1, 2: the ratios are 1, 2 and 1.5.
    const ratios = [1, 2, 1.5]
    const s = ratios.reduce((a, b) => a + b, 0) / ratios.reduce((a, b) => a + b * b, 0)
    const expected = ratios.reduce((a, r) => a + Math.abs(s * r - 1), 0) / 3
    const r = embeddingDistortion(
      [
        [0, 1, 2],
        [1, 0, 1],
        [2, 1, 0],
      ],
      [[0], [1], [3]],
      'euclidean',
    )
    expect(r.average).toBeCloseTo(expected, 12)
    expect(r.worst).toBeCloseTo(2, 12)
  })

  it('is invariant to scaling the embedding (property)', () => {
    fc.assert(
      fc.property(fc.double({ min: 0.1, max: 10, noNaN: true }), (c) => {
        const pts = [
          [0, 0],
          [1, 2],
          [-1, 0.5],
          [3, 1],
        ]
        const g = [
          [0, 2, 1, 3],
          [2, 0, 2, 2],
          [1, 2, 0, 4],
          [3, 2, 4, 0],
        ]
        const a = embeddingDistortion(g, pts, 'euclidean')
        const b = embeddingDistortion(
          g,
          pts.map((p) => p.map((v) => v * c)),
          'euclidean',
        )
        expect(b.average).toBeCloseTo(a.average, 9)
        expect(b.worst).toBeCloseTo(a.worst, 9)
      }),
    )
  })
})

describe('transitiveClosure', () => {
  it('lists the ancestors of every node, and relates ancestors and descendants both ways', () => {
    const c = transitiveClosure(rootTree(pathGraph(3), 0))
    expect(c.pairs).toEqual([
      [1, 0],
      [2, 1],
      [2, 0],
    ])
    expect(c.related.map((s) => [...s].sort())).toEqual([
      [1, 2],
      [0, 2],
      [0, 1],
    ])
  })

  it('has as many pairs as the sum of the depths', () => {
    const tree = rootTree(balancedTree(2, 3), 0)
    const total = Array.from(tree.depth).reduce((a, b) => a + b, 0)
    expect(transitiveClosure(tree).pairs.length).toBe(total)
  })
})

describe('reconstructionScores', () => {
  it('is perfect when related nodes are the nearest, and the mean rank counts the nearer unrelated nodes', () => {
    const related = [new Set([1]), new Set([0]), new Set<number>()]
    expect(reconstructionScores([[0], [1], [10]], related, 'euclidean')).toEqual({ meanRank: 1, map: 1 })
    // Node 2 is nearer to each of the pair than they are to each other: each related node has rank 2.
    const worse = reconstructionScores([[0], [5], [1]], related, 'euclidean')
    expect(worse.meanRank).toBe(2)
  })
})

describe('poincareEmbedding', () => {
  const tree = rootTree(balancedTree(2, 3), 0)
  const { pairs, related } = transitiveClosure(tree)
  const options = { dimension: 2, epochs: 150, rate: 0.3, negatives: 5, burnIn: 10 }

  it('lowers the loss and reconstructs the hierarchy in the Poincare ball, inside the ball', () => {
    const calls: number[] = []
    const fit = poincareEmbedding(pairs, 15, options, key(0), (epoch) => calls.push(epoch))
    expect(calls.length).toBe(options.epochs + 1)
    expect(fit.loss.length).toBe(options.epochs)
    expect(fit.loss[fit.loss.length - 1]).toBeLessThan((fit.loss[0] as number) * 0.7)
    const rows = toArray(fit.embedding) as number[][]
    for (const p of rows) expect(Math.hypot(...p)).toBeLessThan(1)
    const scores = reconstructionScores(fit.embedding, related)
    expect(scores.map).toBeGreaterThan(0.8)
    expect(scores.meanRank).toBeLessThan(2)
  })

  it('keeps the hyperboloid constraint when trained on the Lorentz model', () => {
    const fit = poincareEmbedding(pairs, 15, { ...options, geometry: 'lorentz', epochs: 60 }, key(1))
    expect(fit.embedding.shape).toEqual([15, 3])
    const rows = toArray(fit.embedding) as number[][]
    for (const p of rows) expect(item(lorentzInner(p, p))).toBeCloseTo(-1, 6)
    expect(reconstructionScores(fit.embedding, related, 'lorentz').map).toBeGreaterThan(0.6)
  })

  it('trains in Euclidean space too', () => {
    const fit = poincareEmbedding(pairs, 15, { ...options, geometry: 'euclidean', epochs: 60, rate: 0.05 }, key(2))
    expect(fit.loss[fit.loss.length - 1]).toBeLessThan(fit.loss[0] as number)
  })

  it('starts uniform in (-0.001, 0.001), and is reproducible from the key', () => {
    const start = poincareEmbedding(pairs, 15, { ...options, epochs: 0 }, key(3)).embedding
    for (const v of toFlat(start)) expect(Math.abs(v)).toBeLessThanOrEqual(0.001)
    const a = poincareEmbedding(pairs, 15, { ...options, epochs: 5 }, key(3)).embedding
    const b = poincareEmbedding(pairs, 15, { ...options, epochs: 5 }, key(3)).embedding
    expect(toArray(a)).toEqual(toArray(b))
  })

  it('rejects a node outside the set and a non-positive rate', () => {
    expect(() => poincareEmbedding([[0, 9]], 3, options, key(0))).toThrow(/outside/)
    expect(() => poincareEmbedding(pairs, 15, { ...options, rate: 0 }, key(0))).toThrow(/rate/)
  })
})
