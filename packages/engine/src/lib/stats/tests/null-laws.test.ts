import { describe, expect, it } from 'vitest'
import { arange, toFlat } from '../../tensor/index.ts'
import { fisherExact, mcnemar } from './contingency.ts'
import { signTest } from './nonparametric.ts'
import { binomTest } from './proportions.ts'

const choose = (n: number, k: number): number => {
  let c = 1
  for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i
  return c
}
const total = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0)

describe('the null law of the exact tests', () => {
  it('is Binomial(n, p) for binomTest, whose tails are its p-values', () => {
    const [k, n, p] = [7, 12, 0.4]
    const law = binomTest(k, n, p).null
    expect(law).toBeDefined()
    const pmf = toFlat(law?.prob(arange(0, n + 1)) ?? arange(0, 1))
    pmf.forEach((v, i) => {
      expect(v).toBeCloseTo(choose(n, i) * p ** i * (1 - p) ** (n - i), 14)
    })
    expect(binomTest(k, n, p, { alternative: 'less' }).pValue).toBeCloseTo(total(pmf.slice(0, k + 1)), 14)
    expect(binomTest(k, n, p, { alternative: 'greater' }).pValue).toBeCloseTo(total(pmf.slice(k)), 14)
    // Two-sided: every outcome no more likely than the observed one.
    const limit = (pmf[k] ?? 0) * (1 + 1e-7)
    expect(binomTest(k, n, p).pValue).toBeCloseTo(total(pmf.filter((v) => v <= limit)), 14)
  })

  it('is Binomial(n, 1/2) of the count above mu0 for signTest, n the values that differ from it', () => {
    const sample = [1.2, 2.3, -0.4, 0.5, 3.1, 0, 0.7, 4.4, -2.2]
    const result = signTest(sample, 0)
    // Eight values differ from zero (one equals it), six above.
    const pmf = toFlat(result.null?.prob(arange(0, 9)) ?? arange(0, 1))
    expect(pmf).toHaveLength(9)
    pmf.forEach((v, i) => {
      expect(v).toBeCloseTo(choose(8, i) / 2 ** 8, 14)
    })
    expect(result.pValue).toBeCloseTo(Math.min(1, 2 * total(pmf.slice(0, 3))), 14)
    expect(signTest(sample, 0, { alternative: 'greater' }).pValue).toBeCloseTo(total(pmf.slice(6)), 14)
  })

  it('is Binomial(b + c, 1/2) of the discordant pairs for the exact McNemar test, and absent otherwise', () => {
    const table = [
      [20, 3],
      [9, 30],
    ]
    const result = mcnemar(table)
    const pmf = toFlat(result.null?.prob(arange(0, 13)) ?? arange(0, 1))
    pmf.forEach((v, i) => {
      expect(v).toBeCloseTo(choose(12, i) / 2 ** 12, 14)
    })
    expect(result.pValue).toBeCloseTo(Math.min(1, 2 * total(pmf.slice(0, 4))), 14)
    expect(mcnemar(table, { exact: false }).null).toBeUndefined()
    expect(
      mcnemar([
        [4, 0],
        [0, 6],
      ]).null,
    ).toBeUndefined()
  })

  it('is the hypergeometric law of the first cell given the margins for a 2 x 2 Fisher test, and absent for larger tables', () => {
    const table = [
      [8, 2],
      [1, 5],
    ]
    const law = fisherExact(table).null
    expect(law).toBeDefined()
    // Margins: 10 in the first row, 9 in the first column, 16 in all; the cell runs from 3 to 9.
    const pmf = toFlat(law?.prob(arange(3, 10)) ?? arange(0, 1))
    expect(total(pmf)).toBeCloseTo(1, 12)
    pmf.forEach((v, i) => {
      const a = 3 + i
      expect(v).toBeCloseTo((choose(10, a) * choose(6, 9 - a)) / choose(16, 9), 12)
    })
    expect(fisherExact(table, { alternative: 'greater' }).pValue).toBeCloseTo(total(pmf.slice(5)), 12)
    expect(fisherExact(table, { alternative: 'less' }).pValue).toBeCloseTo(total(pmf.slice(0, 6)), 12)
    const limit = (pmf[5] ?? 0) * (1 + 1e-14)
    expect(fisherExact(table).pValue).toBeCloseTo(total(pmf.filter((v) => v <= limit)), 12)
    expect(
      fisherExact(
        [
          [3, 1, 2],
          [1, 4, 1],
        ],
        { seed: 1 },
      ).null,
    ).toBeUndefined()
    expect(
      fisherExact([
        [0, 0],
        [3, 4],
      ]).null,
    ).toBeUndefined()
  })
})
