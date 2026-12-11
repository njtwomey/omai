import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { key, normal } from '../random/index.ts'
import { item, mul, tensor, toArray, toFlat, type Value, zerosLike } from '../tensor/index.ts'
import { freeBitsKl, gaussianKl } from './generative.ts'

const mu = [
  [1, -0.5, 0.3],
  [0.2, 0.7, -1],
  [-0.4, 0.1, 0.9],
  [0.6, -0.8, 0],
]
const s = [
  [0.1, -0.4, 0.3],
  [-0.2, 0.5, 0],
  [0.3, -0.1, -0.6],
  [0, 0.2, 0.4],
]
/** The batch-mean KL of each dimension, by the definition. */
const perDim = [0, 1, 2].map(
  (j) =>
    mu.reduce(
      (a, row, i) =>
        a +
        0.5 *
          ((row[j] as number) ** 2 + Math.exp((s[i] as number[])[j] as number) - 1 - ((s[i] as number[])[j] as number)),
      0,
    ) / mu.length,
)

describe('gaussianKl perDimension', () => {
  it('returns the batch-mean KL of each latent dimension, by the definition', () => {
    const out = gaussianKl(mu, s, { perDimension: true })
    expect(out.shape).toEqual([3])
    for (const [j, v] of Array.from(toFlat(out)).entries()) expect(v).toBeCloseTo(perDim[j] as number, 12)
  })

  it('sums to the default KL, for the mean and for the sum reduction', () => {
    const total = perDim.reduce((a, b) => a + b, 0)
    expect(item(gaussianKl(mu, s))).toBeCloseTo(total, 12)
    const each = Array.from(toFlat(gaussianKl(mu, s, { perDimension: true, reduction: 'sum' })))
    expect(each.reduce((a, b) => a + b, 0)).toBeCloseTo(total * mu.length, 12)
  })

  it("keeps every sample's row with reduction 'none' and the trailing axes of a higher-rank posterior", () => {
    expect(gaussianKl(mu, s, { perDimension: true, reduction: 'none' }).shape).toEqual([4, 3])
    const cube = normal(key(0), [5, 2, 3])
    expect(gaussianKl(cube, zerosLike(cube), { perDimension: true }).shape).toEqual([2, 3])
  })

  it('exposes a collapsed unit: a dimension at the prior has zero KL', () => {
    const out = Array.from(
      toFlat(
        gaussianKl(
          [
            [2, 0],
            [-2, 0],
          ],
          [
            [0, 0],
            [0, 0],
          ],
          { perDimension: true },
        ),
      ),
    )
    expect(out[0]).toBeCloseTo(2, 12)
    expect(out[1]).toBeCloseTo(0, 14)
  })
})

describe('freeBitsKl', () => {
  it('is the plain batch-mean KL at tau = 0', () => {
    expect(item(freeBitsKl(mu, s, { tau: 0 }))).toBeCloseTo(item(gaussianKl(mu, s)), 12)
  })

  it('lifts each dimension below tau to tau: the sum of max(tau, KL_j)', () => {
    for (const tau of [0.05, 0.3, 1]) {
      const expected = perDim.reduce((a, v) => a + Math.max(tau, v), 0)
      expect(item(freeBitsKl(mu, s, { tau }))).toBeCloseTo(expected, 12)
    }
    // Per-dimension KLs [2, 0] at tau 0.5 give 2 + 0.5.
    expect(
      item(
        freeBitsKl(
          [
            [2, 0],
            [-2, 0],
          ],
          [
            [0, 0],
            [0, 0],
          ],
          { tau: 0.5 },
        ),
      ),
    ).toBeCloseTo(2.5, 12)
  })

  it('shares one floor within a group: the group KL is the sum of its dimensions', () => {
    const m = [
      [2, 0, 0],
      [-2, 0, 0],
    ]
    const z = zerosLike(tensor(m))
    // KL per dimension [2, 0, 0]; the group {0, 1} has KL 2, dimension 2 stands alone and is lifted to 0.5.
    expect(item(freeBitsKl(m, z, { tau: 0.5, groups: [[0, 1]] }))).toBeCloseTo(2.5, 12)
    // A group with KL below tau costs tau once, not once per dimension: {1, 2} costs 0.5, dimension 0 costs 2.
    expect(item(freeBitsKl(m, z, { tau: 0.5, groups: [[1, 2]] }))).toBeCloseTo(2.5, 12)
    expect(item(freeBitsKl(m, z, { tau: 0.5 }))).toBeCloseTo(3, 12)
  })

  it('has no gradient on a dimension below tau and the KL gradient on the others', () => {
    const m = tensor([
      [2, 0.3],
      [-2, -0.3],
    ])
    const g = toArray(grad((x: Value) => freeBitsKl(x, zerosLike(x), { tau: 0.5 }))(m)) as number[][]
    // dKL_0 / d mu_n0 = mu_n0 / N; KL_1 = 0.045 < 0.5 is clamped.
    expect(g[0]?.[0]).toBeCloseTo(1, 12)
    expect(g[1]?.[0]).toBeCloseTo(-1, 12)
    expect(g[0]?.[1]).toBeCloseTo(0, 14)
    expect(g[1]?.[1]).toBeCloseTo(0, 14)
  })

  it('has a gradient in the log-variance too: 0.5 (exp(s) - 1) / N on a dimension above tau', () => {
    const m = tensor([[3], [-3]])
    const g = toArray(grad((x: Value) => freeBitsKl(m, x, { tau: 0.1 }))(tensor([[0.4], [-0.2]]))) as number[][]
    expect(g[0]?.[0]).toBeCloseTo((0.5 * (Math.exp(0.4) - 1)) / 2, 12)
    expect(g[1]?.[0]).toBeCloseTo((0.5 * (Math.exp(-0.2) - 1)) / 2, 12)
  })

  it('refuses a negative tau, other shapes, and groups that leave [0, k), repeat a dimension or are empty', () => {
    expect(() => freeBitsKl(mu, s, { tau: -1 })).toThrow(/tau/)
    expect(() => freeBitsKl(mu, s, { tau: Number.NaN })).toThrow(/tau/)
    expect(() => freeBitsKl([1, 2], [0, 0])).toThrow(/\[N, k\]/)
    expect(() => freeBitsKl(mu, [[0, 0, 0]])).toThrow(/\[N, k\]/)
    expect(() => freeBitsKl(mu, s, { groups: [[0, 3]] })).toThrow(/group index 3/)
    expect(() => freeBitsKl(mu, s, { groups: [[0], [0, 1]] })).toThrow(/twice/)
    expect(() => freeBitsKl(mu, s, { groups: [[]] })).toThrow(/no dimensions/)
  })

  it('matches the definition, written out coordinate by coordinate, on random posteriors', () => {
    const m = normal(key(5), [16, 4])
    const logVar = mul(normal(key(6), [16, 4]), 0.5)
    const rows = toArray(m) as number[][]
    const lv = toArray(logVar) as number[][]
    const tau = 0.6
    let expected = 0
    for (let j = 0; j < 4; j++) {
      let kl = 0
      for (let i = 0; i < 16; i++)
        kl +=
          0.5 *
          (((rows[i] as number[])[j] as number) ** 2 +
            Math.exp((lv[i] as number[])[j] as number) -
            ((lv[i] as number[])[j] as number) -
            1)
      expected += Math.max(tau, kl / 16)
    }
    expect(item(freeBitsKl(m, logVar, { tau }))).toBeCloseTo(expected, 12)
  })
})
