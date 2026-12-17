import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { cca } from '../decomposition/index.ts'
import { lstsq } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { corrcoef } from '../stats/index.ts'
import { matmul, mean, square, sub, sum, toArray, toFlat } from '../tensor/index.ts'
import {
  canonicalCorrelations,
  canonicalDirections,
  meanCca,
  procrustesSimilarity,
  pwcca,
  svcca,
} from './similarity.ts'

const gaussian = (seed: number, n: number, d: number): number[][] => toArray(normal(key(seed), [n, d])) as number[][]

// Four points and three centred orthonormal columns (half a Hadamard matrix without its constant column).
const h = [
  [0.5, 0.5, 0.5],
  [0.5, -0.5, -0.5],
  [-0.5, 0.5, -0.5],
  [-0.5, -0.5, 0.5],
]
const cols = (m: number[][], ...c: number[]): number[][] => m.map((r) => c.map((j) => r[j] as number))

describe('canonical correlations', () => {
  it('are all 1 for a representation and an invertible linear map of it, whatever the map', () => {
    const x = gaussian(1, 40, 3)
    const map = gaussian(2, 3, 3)
    const y = toArray(matmul(x, map)) as number[][]
    for (const r of canonicalCorrelations(x, y)) expect(r).toBeCloseTo(1, 9)
    expect(meanCca(x, y)).toBeCloseTo(1, 9)
  })

  it('are the multiple correlation when the second representation is a single column', () => {
    const x = gaussian(3, 60, 3)
    const noise = gaussian(4, 60, 1)
    const y = x.map((row, i) => [(row[0] as number) + 0.5 * (row[1] as number) + (noise[i]?.[0] ?? 0)])
    // The regression route: the correlation of y with its least-squares fit on x and an intercept.
    const design = x.map((r) => [...r, 1])
    const fitted = matmul(
      design,
      lstsq(
        design,
        y.map((r) => r[0] as number),
      ),
    )
    const multiple = toArray(
      corrcoef(
        fitted,
        y.map((r) => r[0] as number),
      ),
    ) as number[][]
    const rho = canonicalCorrelations(x, y)
    expect(rho).toHaveLength(1)
    expect(rho[0]).toBeCloseTo(multiple[0]?.[1] as number, 9)
  })

  it('agree with the NIPALS canonical correlation analysis of decomposition to three decimals', () => {
    const z = gaussian(5, 80, 2)
    const x = z.map((r, i) => [r[0] as number, r[1] as number, (gaussian(6, 80, 1)[i]?.[0] ?? 0) * 0.5])
    const w = gaussian(7, 80, 2)
    const y = z.map((r, i) => [(r[0] as number) + 0.8 * (w[i]?.[0] ?? 0), (r[1] as number) * 0.5 + (w[i]?.[1] ?? 0)])
    const closed = canonicalCorrelations(x, y)
    const nipals = cca.with({ nComponents: 2 }).fit({ x, y }).params.correlations
    expect(nipals).toHaveLength(2)
    for (const [i, r] of nipals.entries()) expect(r).toBeCloseTo(closed[i] as number, 3)
  })

  it('are 1 and 0 for the columns of a Hadamard basis shared in one direction only', () => {
    const rho = canonicalCorrelations(cols(h, 0, 1), cols(h, 0, 2))
    expect(rho[0]).toBeCloseTo(1, 12)
    expect(rho[1]).toBeCloseTo(0, 12)
    expect(meanCca(cols(h, 0, 1), cols(h, 0, 2))).toBeCloseTo(0.5, 12)
  })

  it('drop the directions a rank-deficient representation does not have', () => {
    const x = gaussian(8, 30, 2)
    const wide = x.map((r) => [r[0] as number, r[1] as number, (r[0] as number) + (r[1] as number)])
    expect(canonicalCorrelations(x, wide)).toHaveLength(2)
  })

  it('refuse representations of different examples, and a constant one', () => {
    expect(() => canonicalCorrelations(gaussian(1, 10, 2), gaussian(2, 9, 2))).toThrow(/same examples/)
    expect(() =>
      canonicalCorrelations(
        [
          [1, 1],
          [1, 1],
          [1, 1],
        ],
        gaussian(2, 3, 2),
      ),
    ).toThrow(/no variance/)
  })

  it('are symmetric in the two representations and between 0 and 1 (property)', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 1000 }),
        fc.integer({ min: 1, max: 4 }),
        fc.integer({ min: 1, max: 4 }),
        (seed, d1, d2) => {
          const x = gaussian(seed, 25, d1)
          const y = gaussian(seed + 1, 25, d2)
          const a = canonicalCorrelations(x, y)
          const b = canonicalCorrelations(y, x)
          expect(a).toHaveLength(Math.min(d1, d2))
          for (const [i, r] of a.entries()) {
            expect(r).toBeGreaterThanOrEqual(0)
            expect(r).toBeLessThanOrEqual(1)
            expect(r).toBeCloseTo(b[i] as number, 9)
          }
        },
      ),
    )
  })
})

describe('SVCCA and projection-weighted CCA', () => {
  it('svcca drops the weak directions, which meanCca would count equally', () => {
    // A strong shared direction and a weak unshared one: mean CCA averages 1 and 0, SVCCA at 90% keeps only the first.
    const x = cols(h, 0, 1).map(([a, b]) => [10 * (a as number), 0.1 * (b as number)])
    const y = cols(h, 0, 2).map(([a, b]) => [10 * (a as number), 0.1 * (b as number)])
    expect(meanCca(x, y)).toBeCloseTo(0.5, 12)
    expect(svcca(x, y, { energy: 0.9 })).toBeCloseTo(1, 12)
    expect(svcca(x, y, { energy: 1 })).toBeCloseTo(0.5, 12)
  })

  it('pwcca weights each correlation by how much of x its variate carries', () => {
    // x = (10 h1, h2), y = (h1, h3): correlations 1 and 0, weights 10 and 1, so 10/11.
    const x = cols(h, 0, 1).map(([a, b]) => [10 * (a as number), b as number])
    const y = cols(h, 0, 2)
    expect(pwcca(x, y)).toBeCloseTo(10 / 11, 12)
    // The weights come from the first argument: swapped, x is the (h1, h3) side with equal weights.
    expect(pwcca(y, x)).toBeCloseTo(0.5, 12)
  })

  it('are 1 for a representation against itself, and invariant to rotating either', () => {
    const x = gaussian(11, 50, 4)
    const theta = 0.7
    const turned = x.map((r) => [
      Math.cos(theta) * (r[0] as number) - Math.sin(theta) * (r[1] as number),
      Math.sin(theta) * (r[0] as number) + Math.cos(theta) * (r[1] as number),
      r[2] as number,
      r[3] as number,
    ])
    expect(svcca(x, x)).toBeCloseTo(1, 9)
    expect(pwcca(x, x)).toBeCloseTo(1, 9)
    expect(svcca(x, turned)).toBeCloseTo(1, 9)
    const y = gaussian(12, 50, 4)
    // Rotating the second representation changes nothing; rotating the first changes the weights, which follow its units.
    const rotatedY = y.map((r) => [-(r[1] as number), r[0] as number, r[2] as number, r[3] as number])
    expect(pwcca(x, rotatedY)).toBeCloseTo(pwcca(x, y), 9)
  })

  it('pwcca lies between the smallest and largest canonical correlation (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 1000 }), (seed) => {
        const x = gaussian(seed, 30, 3)
        const y = gaussian(seed + 7, 30, 3)
        const rho = canonicalCorrelations(x, y)
        const p = pwcca(x, y)
        expect(p).toBeGreaterThanOrEqual(Math.min(...rho) - 1e-9)
        expect(p).toBeLessThanOrEqual(Math.max(...rho) + 1e-9)
      }),
    )
  })

  it('svcca refuses an energy outside (0, 1]', () => {
    expect(() => svcca(gaussian(1, 10, 2), gaussian(2, 10, 2), { energy: 0 })).toThrow(/energy/)
  })
})

describe('procrustesSimilarity', () => {
  it('is (a + b) / sqrt(2 (a^2 + b^2)) for orthonormal columns scaled by a and b', () => {
    const x = cols(h, 0, 1)
    const y = cols(h, 0, 1).map(([p, q]) => [(p as number) * 1, (q as number) * 0.5])
    expect(procrustesSimilarity(x, y)).toBeCloseTo(1.5 / Math.sqrt(2.5), 12)
  })

  it('is 1 up to a rotation, a scaling and a shift, and is symmetric', () => {
    const x = gaussian(21, 30, 3)
    const q = [
      [0, -1, 0],
      [1, 0, 0],
      [0, 0, 1],
    ]
    const y = (toArray(matmul(x, q)) as number[][]).map((r) => r.map((v) => 3 * v + 5))
    expect(procrustesSimilarity(x, y)).toBeCloseTo(1, 9)
    const z = gaussian(22, 30, 3)
    expect(procrustesSimilarity(x, z)).toBeCloseTo(procrustesSimilarity(z, x), 12)
  })

  it('is below 1 when a direction is stretched, where mean CCA stays at 1', () => {
    const x = gaussian(23, 50, 3)
    const y = x.map((r) => [8 * (r[0] as number), r[1] as number, r[2] as number])
    expect(procrustesSimilarity(x, y)).toBeLessThan(0.95)
    expect(meanCca(x, y)).toBeCloseTo(1, 9)
  })

  it('stays in [0, 1] (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 1000 }), (seed) => {
        const s = procrustesSimilarity(gaussian(seed, 20, 3), gaussian(seed + 3, 20, 2))
        expect(s).toBeGreaterThanOrEqual(0)
        expect(s).toBeLessThanOrEqual(1 + 1e-12)
      }),
    )
  })

  it('is 0 for a representation with no variance, on either side, and is not thrown on rounding noise', () => {
    const y = gaussian(1, 3, 1)
    expect(procrustesSimilarity([[1], [1], [1]], y)).toBe(0)
    expect(procrustesSimilarity(y, [[1], [1], [1]])).toBe(0)
    expect(
      procrustesSimilarity(
        [
          [0, 0],
          [0, 0],
          [0, 0],
        ],
        gaussian(2, 3, 2),
      ),
    ).toBe(0)
    // A constant that is not exact in binary: the centred rows are 1e-17 of the values, not zero.
    expect(procrustesSimilarity([[0.1], [0.1], [0.1], [0.1], [0.1], [0.1], [0.1]], gaussian(3, 7, 1))).toBe(0)
    // Two representations that both lack variance.
    expect(procrustesSimilarity([[1], [1], [1]], [[4], [4], [4]])).toBe(0)
  })
})

describe('canonical directions and the ridge', () => {
  const x = gaussian(11, 30, 4)
  const y = toArray(matmul(x, gaussian(12, 4, 3))) as number[][]
  const noisy = toArray(sub(y, normal(key(13), [30, 3]))) as number[][]
  const variance = (side: number[][], directions: unknown): number[] => {
    const variates = matmul(side, directions as number[][])
    return toFlat(sum(square(sub(variates, mean(variates, 0, true))), 0)).map((v) => v / (side.length - 1))
  }

  it('give unit-variance variates whose correlations are the canonical ones without a ridge', () => {
    const found = canonicalDirections(x, noisy)
    const rho = canonicalCorrelations(x, noisy)
    expect(found.correlations).toEqual(rho)
    for (const [k, r] of found.sampleCorrelations.entries()) expect(r).toBeCloseTo(rho[k] as number, 10)
    for (const v of [...variance(x, found.a), ...variance(noisy, found.b)]) expect(v).toBeCloseTo(1, 10)
    const reached = toArray(
      corrcoef(
        toFlat(matmul(x, found.a)).filter((_, i) => i % 3 === 0),
        toFlat(matmul(noisy, found.b)).filter((_, i) => i % 3 === 0),
      ),
    ) as number[][]
    expect(reached[0]?.[1]).toBeCloseTo(rho[0] as number, 10)
  })

  it('shrink with the ridge, and more columns than examples no longer correlate perfectly', () => {
    const wide = gaussian(14, 10, 12)
    const other = gaussian(15, 10, 3)
    expect(canonicalCorrelations(wide, other)[0]).toBeCloseTo(1, 9)
    const at = [0.01, 0.1, 1, 10].map((reg) => canonicalCorrelations(wide, other, { reg })[0] as number)
    for (let i = 1; i < at.length; i++) expect(at[i]).toBeLessThan(at[i - 1] as number)
    expect(at[at.length - 1]).toBeLessThan(0.6)
    // The variates still correlate more than the penalised value says.
    const found = canonicalDirections(wide, other, { reg: 1, nComponents: 2 })
    expect(found.a.shape).toEqual([12, 2])
    for (const [k, r] of found.sampleCorrelations.entries()) expect(r).toBeGreaterThan(found.correlations[k] as number)
  })

  it('refuse a negative ridge and too many components', () => {
    expect(() => canonicalCorrelations(x, y, { reg: -1 })).toThrow(/reg/)
    expect(() => canonicalDirections(x, noisy, { nComponents: 4 })).toThrow(/nComponents/)
  })
})
