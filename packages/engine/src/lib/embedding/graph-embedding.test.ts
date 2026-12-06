import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { balancedTree, completeGraph, cycleGraph, graph, karateClubGraph, pathGraph } from '../graph/index.ts'
import { key } from '../random/index.ts'
import { matmul, sum, toArray, toFlat, transpose } from '../tensor/index.ts'
import { netmf, node2vecEmbedding, walkCooccurrence, walkMatrix } from './graph-embedding.ts'

const at = (x: readonly (readonly number[])[], i: number, j: number): number => x[i]?.[j] ?? Number.NaN

/** The matrix straight from the definition, with plain loops, as an independent route. */
function direct(a: number[][], window: number, b: number): number[][] {
  const n = a.length
  const d = a.map((row) => row.reduce((s, v) => s + v, 0))
  const vol = d.reduce((s, v) => s + v, 0)
  const p = a.map((row, i) => row.map((v) => v / (d[i] ?? 1)))
  let power = p
  const total = p.map((row) => [...row])
  for (let r = 2; r <= window; r++) {
    const prev = power
    power = prev.map((_, i) => p.map((__, j) => prev[i]?.reduce((s, v, k) => s + v * at(p, k, j), 0) ?? 0))
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) (total[i] as number[])[j] = at(total, i, j) + at(power, i, j)
  }
  return total.map((row) => row.map((v, j) => (vol * v) / (b * window * (d[j] ?? 1))))
}

const adjacencyOf = (g: ReturnType<typeof graph>): number[][] => {
  const a: number[][] = Array.from({ length: g.n }, () => Array.from({ length: g.n }, () => 0))
  for (const e of g.edges) {
    ;(a[e.source] as number[])[e.target] = e.weight
    ;(a[e.target] as number[])[e.source] = e.weight
  }
  return a
}

const close = (x: number[][], y: number[][], tol = 1e-12): void => {
  for (const [i, row] of x.entries())
    for (const [j, v] of row.entries()) expect(Math.abs(v - at(y, i, j))).toBeLessThanOrEqual(tol)
}

describe('walkMatrix', () => {
  it('has the closed form of the complete graph: n / ((n - 1) b) off the diagonal for one step', () => {
    const m = toArray(walkMatrix(completeGraph(4), { window: 1, negatives: 2 })) as number[][]
    expect(at(m, 0, 1)).toBeCloseTo(4 / (3 * 2), 12)
    expect(at(m, 2, 2)).toBe(0)
  })

  it('agrees with the definition on a small weighted graph for several windows', () => {
    const g = graph([
      [0, 1, 2],
      [1, 2],
      [2, 3, 0.5],
      [3, 0],
      [1, 3],
    ])
    for (const window of [1, 2, 5]) {
      const got = toArray(walkMatrix(g, { window, negatives: 3 })) as number[][]
      close(got, direct(adjacencyOf(g), window, 3))
    }
  })

  it('is symmetric and satisfies sum_j M_ij d_j = vol / b for every node (property)', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 3, max: 9 }),
        fc.integer({ min: 1, max: 6 }),
        fc.integer({ min: 1, max: 4 }),
        (n, window, b) => {
          const g = cycleGraph(n)
          const m = walkMatrix(g, { window, negatives: b })
          const rows = toArray(m) as number[][]
          const t = toArray(transpose(m)) as number[][]
          close(rows, t)
          // Degrees are all 2 on a cycle, so vol = 2n.
          const weighted = toFlat(sum(m, -1)).map((s) => 2 * s)
          for (const s of weighted) expect(s).toBeCloseTo((2 * n) / b, 10)
        },
      ),
    )
  })

  it('leaves isolated nodes with zero rows and columns', () => {
    const m = toArray(walkMatrix(graph([[0, 1]], { nodes: 3 }), { window: 2 })) as number[][]
    expect(m[2]).toEqual([0, 0, 0])
    expect(m.map((r) => r[2])).toEqual([0, 0, 0])
  })

  it('rejects a window below 1', () => {
    expect(() => walkMatrix(pathGraph(3), { window: 0 })).toThrow(/window/)
  })
})

describe('netmf', () => {
  it('the eigenpair route with all eigenpairs equals the exact matrix, so the Gram matrices agree', () => {
    const g = karateClubGraph()
    const exact = netmf(g, { window: 4, negatives: 1, dimension: 8 })
    const viaEigen = netmf(g, { window: 4, negatives: 1, dimension: 8, eigenpairs: g.n })
    const gram = (z: typeof exact.embedding): number[][] => toArray(matmul(z, transpose(z))) as number[][]
    close(gram(exact.embedding), gram(viaEigen.embedding), 1e-7)
    const s1 = toFlat(exact.singularValues)
    const s2 = toFlat(viaEigen.singularValues)
    for (const [i, v] of s1.entries()) expect(v).toBeCloseTo(s2[i] ?? Number.NaN, 7)
  })

  it('a few eigenpairs approximate the exact matrix for a large window', () => {
    const g = balancedTree(2, 4)
    const exact = toFlat(netmf(g, { window: 40, dimension: 2 }).singularValues)
    const approx = toFlat(netmf(g, { window: 40, dimension: 2, eigenpairs: 12 }).singularValues)
    expect(approx[0]).toBeCloseTo(exact[0] as number, 0)
  })

  it('embeds with the shape asked for and orders singular values', () => {
    const r = netmf(cycleGraph(8), { window: 3, dimension: 3 })
    expect(r.embedding.shape).toEqual([8, 3])
    const s = toFlat(r.singularValues)
    expect(s.every((v, i) => i === 0 || (s[i - 1] as number) >= v - 1e-12)).toBe(true)
  })

  it('has the known singular values of the complete graph: log(4/3) times 3, 1, 1, 1', () => {
    // M = 4/3 off the diagonal and 0 on it, so log max(M, 1) = log(4/3) (J - I), whose spectrum is 3, -1, -1, -1.
    const s = toFlat(netmf(completeGraph(4), { window: 1, dimension: 4 }).singularValues)
    const c = Math.log(4 / 3)
    const expected = [3 * c, c, c, c]
    for (const [i, v] of s.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, 10)
  })

  it('rejects a dimension above the number of nodes', () => {
    expect(() => netmf(pathGraph(3), { window: 2, dimension: 4 })).toThrow(/dimension/)
  })
})

describe('walkCooccurrence', () => {
  it('counts both directions within the window and totals the pairs', () => {
    const { counts, total } = walkCooccurrence([[0, 1, 2, 1]], 3, 2)
    // Pairs: (0,1) (0,2) (1,2) (1,1) (2,1); each is counted in both directions.
    expect(toArray(counts)).toEqual([
      [0, 1, 1],
      [1, 2, 2],
      [1, 2, 0],
    ])
    expect(total).toBe(10)
  })

  it('has total equal to the sum of the counts and symmetric counts (property)', () => {
    fc.assert(
      fc.property(
        fc.array(fc.array(fc.integer({ min: 0, max: 4 }), { minLength: 1, maxLength: 8 }), {
          minLength: 1,
          maxLength: 4,
        }),
        fc.integer({ min: 1, max: 3 }),
        (walks, window) => {
          const { counts, total } = walkCooccurrence(walks, 5, window)
          expect(toFlat(sum(counts))[0]).toBe(total)
          close(toArray(counts) as number[][], toArray(transpose(counts)) as number[][], 0)
        },
      ),
    )
  })

  it('rejects a node outside the graph', () => {
    expect(() => walkCooccurrence([[0, 5]], 3, 1)).toThrow(/out of range/)
  })
})

describe('node2vecEmbedding', () => {
  // Two triangles joined by one edge: nodes in the same triangle should be closer than nodes across.
  const g = graph([
    [0, 1],
    [1, 2],
    [0, 2],
    [3, 4],
    [4, 5],
    [3, 5],
    [2, 3],
  ])
  const cosine = (z: number[][], i: number, j: number): number => {
    const zi = z[i] ?? []
    const zj = z[j] ?? []
    const dot = zi.reduce((s, v, k) => s + v * (zj[k] ?? 0), 0)
    return dot / (Math.hypot(...zi) * Math.hypot(...zj))
  }

  it('returns rows in node order with the dimension asked and is reproducible from the key', () => {
    const options = { dimension: 4, walksPerNode: 8, length: 10, window: 2, epochs: 2 }
    const a = node2vecEmbedding(g, options, key(1))
    const b = node2vecEmbedding(g, options, key(1))
    expect(a.vectors.shape).toEqual([6, 4])
    expect(a.contexts.shape).toEqual([6, 4])
    expect(toArray(a.vectors)).toEqual(toArray(b.vectors))
  })

  it('puts nodes of one community closer than nodes of the other', () => {
    const r = node2vecEmbedding(
      g,
      { dimension: 8, walksPerNode: 40, length: 12, window: 3, epochs: 8, negatives: 3 },
      key(3),
    )
    const z = toArray(r.vectors) as number[][]
    const within = (cosine(z, 0, 1) + cosine(z, 0, 2) + cosine(z, 4, 5) + cosine(z, 3, 5)) / 4
    const across = (cosine(z, 0, 4) + cosine(z, 0, 5) + cosine(z, 1, 4) + cosine(z, 1, 5)) / 4
    expect(within).toBeGreaterThan(across)
  })

  it('rejects a non-positive return parameter', () => {
    expect(() => node2vecEmbedding(g, { p: 0 }, key(0))).toThrow(/positive/)
  })
})
