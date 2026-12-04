import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { pairKey } from './_build.ts'
import { type EdgeInput, graph } from './index.ts'

/** An edge list over `n` nodes with repeats and self-loops: `[u, v, weight]`. */
const edgeLists = fc.integer({ min: 1, max: 12 }).chain((n) =>
  fc.tuple(
    fc.constant(n),
    fc.array(
      fc.tuple(fc.integer({ min: 0, max: n - 1 }), fc.integer({ min: 0, max: n - 1 }), fc.integer({ min: -3, max: 6 })),
      {
        maxLength: 40,
      },
    ),
  ),
)

describe('graph construction (property)', () => {
  it("lists each node's neighbours ascending, repeated entries by edge position, as a sort of the edge ends gives", () => {
    fc.assert(
      fc.property(edgeLists, fc.boolean(), ([n, input], directed) => {
        const edges: EdgeInput[] = input.map(([u, v, w]) => [u, v, w])
        const g = graph(edges, { nodes: n, directed, duplicates: 'sum' })
        // The reference: every edge end as [row, neighbour, edge], sorted by row, neighbour and edge.
        const side = (a: 'out' | 'in'): number[][] => {
          const ends: number[][] = []
          g.edges.forEach((e, k) => {
            if (!directed) {
              ends.push([e.source, e.target, k])
              if (e.source !== e.target) ends.push([e.target, e.source, k])
            } else ends.push(a === 'out' ? [e.source, e.target, k] : [e.target, e.source, k])
          })
          return ends.sort(
            (p, q) => (p[0] ?? 0) - (q[0] ?? 0) || (p[1] ?? 0) - (q[1] ?? 0) || (p[2] ?? 0) - (q[2] ?? 0),
          )
        }
        for (const a of directed ? (['out', 'in'] as const) : (['out'] as const)) {
          const want = side(a)
          const got = g[a]
          expect(Array.from(got.indices)).toEqual(want.map((x) => x[1]))
          expect(Array.from(got.edges)).toEqual(want.map((x) => x[2]))
          expect(Array.from(got.weights)).toEqual(want.map((x) => g.edges[x[2] ?? 0]?.weight))
          expect(Array.from(got.indptr)).toEqual(
            Array.from({ length: n + 1 }, (_, v) => want.filter((x) => (x[0] ?? 0) < v).length),
          )
        }
      }),
    )
  })

  it('keeps one edge per pair, summing repeated weights, whichever way a pair is written', () => {
    fc.assert(
      fc.property(edgeLists, ([n, input]) => {
        const g = graph(
          input.map(([u, v, w]): EdgeInput => [u, v, w]),
          { nodes: n, duplicates: 'sum' },
        )
        const want = new Map<string, number>()
        for (const [u, v, w] of input) {
          const key = `${Math.min(u, v)},${Math.max(u, v)}`
          want.set(key, (want.get(key) ?? 0) + w)
        }
        expect(g.edges.length).toBe(want.size)
        for (const e of g.edges) expect(e.weight).toBe(want.get(`${e.source},${e.target}`))
      }),
    )
  })
})

describe('pairKey', () => {
  it('tells every ordered pair apart, below the limit as a number and beyond it as text', () => {
    const limit = 2 ** 26
    const pairs: [number, number][] = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 2],
      [2, 1],
      [limit - 1, limit - 1],
      [limit - 1, 0],
      [0, limit - 1],
      [limit, 0],
      [0, limit],
      [limit, limit],
      [limit + 1, 7],
    ]
    const keys = pairs.map(([u, v]) => pairKey(u, v))
    expect(new Set(keys).size).toBe(pairs.length)
    expect(typeof pairKey(3, 4)).toBe('number')
    expect(typeof pairKey(limit, 4)).toBe('string')
    // A pair of numbers never collides with a text key.
    expect(pairKey(limit - 1, limit - 1)).toBeLessThan(2 ** 53)
  })
})
