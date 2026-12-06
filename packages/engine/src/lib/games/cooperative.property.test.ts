import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import {
  banzhafIndex,
  type CoalitionalGame,
  coalitionalGame,
  coalitionValue,
  corePoint,
  excesses,
  isConvex,
  isInCore,
  isSuperadditive,
  leastCore,
  nucleolus,
  sampledShapley,
  shapleyInteractionIndex,
  shapleyValue,
  unanimityGame,
} from './index.ts'

const RUNS = 30

/** A random game with worths in [0, 1) (integers sometimes, to produce ties and symmetric players). */
const game: fc.Arbitrary<CoalitionalGame> = fc.integer({ min: 2, max: 5 }).chain((n) =>
  fc
    .array(fc.oneof(fc.double({ min: 0, max: 1, noNaN: true }), fc.integer({ min: 0, max: 2 })), {
      minLength: 2 ** n - 1,
      maxLength: 2 ** n - 1,
    })
    .map((ws) => coalitionalGame(n, [0, ...ws])),
)

/** A convex game: the worth is a convex function of a weighted size. */
const convex: fc.Arbitrary<CoalitionalGame> = fc
  .tuple(
    fc.integer({ min: 2, max: 5 }),
    fc.array(fc.double({ min: 0.1, max: 2, noNaN: true }), { minLength: 5, maxLength: 5 }),
  )
  .map(([n, w]) =>
    coalitionalGame(n, (s) => {
      let t = 0
      for (const i of s) t += w[i] ?? 1
      return t * t
    }),
  )

describe('Shapley value axioms', () => {
  it('is efficient, gives null players nothing and treats symmetric players alike', () => {
    fc.assert(
      fc.property(game, (g) => {
        const phi = shapleyValue(g)
        let total = 0
        for (const v of phi) total += v
        expect(total).toBeCloseTo(g.values[g.values.length - 1] ?? 0, 10)
        for (let i = 0; i < g.n; i++) {
          let isNull = true
          for (let m = 0; m < g.values.length; m++)
            if (!((m >> i) & 1) && Math.abs((g.values[m | (1 << i)] ?? 0) - (g.values[m] ?? 0)) > 0) isNull = false
          if (isNull) expect(phi[i]).toBeCloseTo(0, 12)
          for (let j = i + 1; j < g.n; j++) {
            let symmetric = true
            for (let m = 0; m < g.values.length; m++)
              if (!((m >> i) & 1) && !((m >> j) & 1) && (g.values[m | (1 << i)] ?? 0) !== (g.values[m | (1 << j)] ?? 0))
                symmetric = false
            if (symmetric) expect(phi[i]).toBeCloseTo(phi[j] ?? 0, 12)
          }
        }
      }),
      { numRuns: RUNS },
    )
  })

  it('is additive, and on unanimity games splits 1 among the members', () => {
    fc.assert(
      fc.property(game, game, (a, b) => {
        if (a.n !== b.n) return
        const sum = coalitionalGame(
          a.n,
          Array.from(a.values, (v, m) => v + (b.values[m] ?? 0)),
        )
        const pa = shapleyValue(a)
        const pb = shapleyValue(b)
        for (const [i, v] of shapleyValue(sum).entries()) expect(v).toBeCloseTo((pa[i] ?? 0) + (pb[i] ?? 0), 10)
        const members = [0, a.n - 1]
        expect(shapleyValue(unanimityGame(a.n, members))[0]).toBeCloseTo(0.5, 12)
      }),
      { numRuns: RUNS },
    )
  })

  it('permutation sampling is unbiased within its standard errors', () => {
    fc.assert(
      fc.property(game, fc.integer({ min: 0, max: 1000 }), (g, s) => {
        const exact = shapleyValue(g)
        const r = sampledShapley(g.n, g, { samples: 400, key: key(s) })
        for (const [i, v] of r.values.entries())
          expect(Math.abs(v - (exact[i] ?? 0))).toBeLessThanOrEqual(6 * (r.standardErrors[i] ?? 0) + 1e-9)
      }),
      { numRuns: RUNS },
    )
  })

  it('lies in the core of convex games', () => {
    fc.assert(
      fc.property(convex, (g) => {
        expect(isConvex(g)).toBe(true)
        expect(isSuperadditive(g)).toBe(true)
        expect(isInCore(g, shapleyValue(g), 1e-9)).toBe(true)
      }),
      { numRuns: RUNS },
    )
  })

  it('the Banzhaf value treats symmetric games uniformly', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 2, max: 6 }),
        fc.array(fc.double({ min: 0, max: 1, noNaN: true }), { minLength: 7, maxLength: 7 }),
        (n, f) => {
          const g = coalitionalGame(n, (s) => f[s.length] ?? 0)
          const beta = banzhafIndex(g)
          for (const b of beta) expect(b).toBeCloseTo(beta[0] ?? 0, 12)
        },
      ),
      { numRuns: RUNS },
    )
  })
})

describe('core and nucleolus', () => {
  it('the nucleolus is an imputation, in the core when the core is non-empty, and lexicographically minimal', () => {
    fc.assert(
      fc.property(game, fc.integer({ min: 0, max: 1000 }), (g, s) => {
        const full = g.values.length - 1
        let singles = 0
        for (let i = 0; i < g.n; i++) singles += g.values[1 << i] ?? 0
        if ((g.values[full] ?? 0) < singles) return
        const x = nucleolus(g)
        let total = 0
        for (const v of x) total += v
        expect(total).toBeCloseTo(g.values[full] ?? 0, 7)
        for (let i = 0; i < g.n; i++) expect(x[i] ?? 0).toBeGreaterThanOrEqual((g.values[1 << i] ?? 0) - 1e-7)
        const eps = leastCore(g).epsilon
        if (eps < -1e-7) expect(isInCore(g, x, 1e-7)).toBe(true)
        if (corePoint(g) === null) expect(eps).toBeGreaterThan(0)
        // A small move along the imputations never improves the sorted excess vector.
        const sorted = (y: readonly number[]): number[] =>
          excesses(g, y)
            .slice(1, full)
            .sort((a, b) => b - a)
        const base = sorted(x)
        const i = s % g.n
        const j = (i + 1 + (s % (g.n - 1))) % g.n
        const y = x.map((v, k) => (k === i ? v + 1e-3 : k === j ? v - 1e-3 : v))
        if ((y[j] ?? 0) >= (g.values[1 << j] ?? 0)) {
          const moved = sorted(y)
          const k = base.findIndex((v, t) => Math.abs(v - (moved[t] ?? 0)) > 1e-9)
          if (k >= 0) expect(base[k] ?? 0).toBeLessThan(moved[k] ?? 0)
        }
      }),
      { numRuns: RUNS },
    )
  })

  it('the prenucleolus of a game whose two players differ only by rounding gives them the same share', () => {
    // A counterexample the property below found (worths of two players that differ by 1e-12): the settled coalition {0} and the
    // settled complement {1, 2, 3} are one equation, and with the two rows both in the program the simplex stopped at a vertex
    // that was not optimal and gave the symmetric players 1.17 and 9.12.
    const worths = [
      0, 0.010000000000000007, 0.22433832629517975, 0.3290670603298284, 3.99999999999479, 4.40999999999453,
      6.118913006981707, 6.6236417410160975, 3.9999999999945066, 4.409999999994231, 6.118913006981357,
      6.6236417410157316, 15.999999999978591, 16.80999999997806, 20.013487687657182, 20.9182164216913,
    ]
    const g = coalitionalGame(4, worths)
    const z = coalitionalGame(4, (s) => {
      let w = 0
      for (const i of s) w += worths[1 << i] ?? 0
      return coalitionValue(g, s) - w
    })
    const pre = nucleolus(z, { pre: true })
    const plain = nucleolus(z)
    expect(pre[2] ?? 0).toBeCloseTo(pre[3] ?? 0, 6)
    for (const [i, v] of plain.entries()) expect(v).toBeCloseTo(pre[i] ?? 0, 6)
  })

  it('the prenucleolus agrees with the nucleolus on zero-normalised superadditive games', () => {
    fc.assert(
      fc.property(convex, (g) => {
        const z = coalitionalGame(g.n, (s) => {
          let w = 0
          for (const i of s) w += g.values[1 << i] ?? 0
          return coalitionValue(g, s) - w
        })
        const a = nucleolus(z)
        const b = nucleolus(z, { pre: true })
        for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] ?? 0, 6)
      }),
      { numRuns: 15 },
    )
  })
})

describe('the Shapley interaction index (property)', () => {
  it('matches the definition by orders of arrival, is symmetric and carries the Shapley values on the diagonal', () => {
    fc.assert(
      fc.property(game, (g) => {
        const n = g.n
        const fact = (k: number): number => (k <= 1 ? 1 : k * fact(k - 1))
        const index = shapleyInteractionIndex(g)
        const phi = shapleyValue(g)
        for (let i = 0; i < n; i++) {
          expect(index[i]?.[i]).toBe(phi[i])
          for (let j = 0; j < n; j++) {
            if (j === i) continue
            let want = 0
            for (let m = 0; m < 2 ** n; m++) {
              if ((m >> i) & 1 || (m >> j) & 1) continue
              let s = 0
              for (let k = 0; k < n; k++) s += (m >> k) & 1
              const v = (mask: number): number => g.values[mask] ?? 0
              const d = v(m | (1 << i) | (1 << j)) - v(m | (1 << i)) - v(m | (1 << j)) + v(m)
              want += ((fact(s) * fact(n - s - 2)) / fact(n - 1)) * d
            }
            expect(index[i]?.[j]).toBeCloseTo(want, 12)
            expect(index[i]?.[j]).toBe(index[j]?.[i])
          }
        }
      }),
      { numRuns: RUNS },
    )
  })

  it('is zero between the players of an additive game', () => {
    const g = coalitionalGame(4, (s) => s.reduce((a, i) => a + i + 1, 0))
    const index = shapleyInteractionIndex(g)
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) expect(index[i]?.[j]).toBeCloseTo(0, 14)
  })
})

describe('the nucleolus of games with subnormal and tiny worths (counterexamples found with the unrestricted worth generator)', () => {
  it('returns an imputation, not NaN, for worths of 2.7e-310 beside a worth of 2 (the interior point failed on these)', () => {
    // Found on 2026-11-13 by CI with a random seed: the program of the second stage had equality rows that differed from the data by
    // the rounding of v(S) + t, and its solution came back NaN.
    const g = coalitionalGame(
      3,
      [
        0, 3.5e-323, 0, 4.580241615493178e-134, 7.675895905417721e-200, 1, 3.100438559060484e-212,
        5.382245978519281e-14,
      ],
    )
    const x = nucleolus(g)
    expect(x.every(Number.isFinite)).toBe(true)
    let total = 0
    for (const v of x) total += v
    expect(total).toBeCloseTo(5.382245978519281e-14, 12)
  })
  it('returns finite allocations for 4-player games with worths of 2.7e-310 and 5e-324', () => {
    const tiny = [
      2.7e-310, 5e-324, 2.7e-310, 1e-300, 2.7e-310, 3e-305, 2.7e-310, 2.7e-310, 1e-323, 2, 2.7e-310, 2.7e-310, 2.7e-310,
      2.7e-310, 1e-299,
    ]
    expect(nucleolus(coalitionalGame(4, [0, ...tiny])).every(Number.isFinite)).toBe(true)
  })
})
