import { describe, expect, it } from 'vitest'
import { skewness } from '../stats/index.ts'
import { arange, exp, mod, mul, neg, sin, stack, toArray, toFlat } from '../tensor/index.ts'
import { copod, ecod, hbos } from './marginal-scores.ts'

const rows = (t: unknown): number[][] => toArray(t as Parameters<typeof toArray>[0]) as number[][]
const flat = (t: unknown): number[] => Array.from(toFlat(t as Parameters<typeof toFlat>[0]))

const i40 = arange(40)
// Integer values 0..7 and multiples of a half, so no value sits on a bin boundary of four equal-width bins.
const grid = stack([mod(i40, 8), mul(mod(mul(i40, 5), 11), 0.5)], 1)

/** HBOS written out: the histogram of each feature by counting, heights over the tallest bin, a floor of half an observation. */
function bruteHbos(train: number[][], bins: number, query: number[][], floor = 0.5): number[][] {
  const d = train[0]?.length ?? 0
  return query.map((q) =>
    Array.from({ length: d }, (_, j) => {
      const col = train.map((r) => r[j] as number)
      const [lo, hi] = [Math.min(...col), Math.max(...col)]
      const width = (hi - lo) / bins
      const counts = Array.from({ length: bins }, () => 0)
      for (const v of col) {
        const slot = Math.min(Math.floor((v - lo) / width), bins - 1)
        counts[slot] = (counts[slot] ?? 0) + 1
      }
      const top = Math.max(...counts)
      const z = q[j] as number
      if (z < lo || z > hi) return Math.log(top / floor)
      const c = counts[Math.min(Math.floor((z - lo) / width), bins - 1)] as number
      return -Math.log(Math.max(c, floor) / top)
    }),
  )
}

describe('hbos', () => {
  const train = rows(grid)
  const queries = [
    [0, 0],
    [3, 2.5],
    [7, 5],
    [-3, 1],
    [4, 20],
    [2.5, 0.5],
  ]

  it('matches the definition written out, per feature and summed, inside and outside the range', () => {
    const fitted = hbos({ bins: 4 }).fit({ x: grid })
    const expected = bruteHbos(train, 4, queries)
    const got = rows(fitted.featureScores(queries))
    for (const [r, row] of expected.entries())
      for (const [j, v] of row.entries()) expect(got[r]?.[j]).toBeCloseTo(v, 12)
    const totals = flat(fitted.anomalyScores(queries))
    for (const [r, row] of expected.entries())
      expect(totals[r]).toBeCloseTo(
        row.reduce((a, b) => a + b, 0),
        12,
      )
  })

  it('charges nothing in the tallest bin, the floor outside the range, and moves with the floor', () => {
    const column = [[0], [1], [1], [2], [3]]
    const fitted = hbos({ bins: 3 }).fit({ x: column })
    expect(rows(fitted.featureScores([[1.5], [0.5], [9], [-1]]))).toEqual([
      [0],
      [Math.log(2)],
      [Math.log(4)],
      [Math.log(4)],
    ])
    const lower = hbos({ bins: 3, floor: 0.25 }).fit({ x: column })
    expect(flat(lower.featureScores([[9]]))[0]).toBeCloseTo(Math.log(8), 12)
  })

  it('flags the rows above its threshold, those in the rare bins of a tailed sample, and labels new rows -1 and 1', () => {
    const tailed = stack([exp(mul(i40, 0.15))], 1)
    const fitted = hbos({ bins: 8, contamination: 0.1 }).fit({ x: tailed })
    const training = flat(fitted.anomalyScores(tailed))
    const flagged = flat(fitted.predict(tailed)).filter((v) => v === -1).length
    expect(flagged).toBe(training.filter((s) => s > fitted.params.threshold).length)
    expect(flagged).toBeGreaterThanOrEqual(1)
    expect(flagged).toBeLessThanOrEqual(8)
    // The rows in the tallest bin score 0 and are never flagged; the largest value is in the rarest bin.
    expect(training[0]).toBe(0)
    expect(training[39]).toBe(Math.max(...training))
    expect(flat(fitted.predict([[1.5], [1e6]]))).toEqual([1, -1])
    expect(flat(fitted.decisionFunction([[1e6]]))[0]).toBeLessThan(0)
  })

  it('uses equal-count bins and their densities when dynamic, so wider bins get lower heights', () => {
    const geometric = exp(mul(arange(20), 0.4))
    const fitted = hbos({ bins: 4, dynamic: true }).fit({ x: stack([geometric], 1) })
    const edges = fitted.params.edges[0] as number[]
    const heights = fitted.params.heights[0] as number[]
    expect(edges.length).toBe(5)
    const widths = heights.map((_, k) => (edges[k + 1] as number) - (edges[k] as number))
    expect(Math.max(...heights)).toBe(1)
    for (let k = 1; k < widths.length; k++) {
      expect(widths[k]).toBeGreaterThan(widths[k - 1] as number)
      expect(heights[k]).toBeLessThan(heights[k - 1] as number)
    }
  })

  it('copes with a constant feature, round-trips through its parameters and refuses bad input', () => {
    const flatColumn = hbos({ bins: 3 }).fit({ x: [[3], [3], [3], [3], [3]] })
    expect(flat(flatColumn.featureScores([[3], [4]]))[0]).toBe(0)
    expect(flat(flatColumn.featureScores([[3], [4]]))[1]).toBeCloseTo(Math.log(10), 12)
    const estimator = hbos({ bins: 4 })
    const fitted = estimator.fit({ x: grid })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(flat(revived.anomalyScores(queries))).toEqual(flat(fitted.anomalyScores(queries)))
    expect(() => hbos({ floor: 0 })).toThrow(/floor/)
    expect(() => hbos({ contamination: 0.9 }).fit({ x: grid })).toThrow(/contamination/)
    expect(() => fitted.anomalyScores([[1, 2, 3]])).toThrow()
  })
})

const i30 = arange(30)
const mixed = stack([exp(mul(i30, 0.1)), neg(exp(mul(mod(mul(i30, 7), 30), 0.1))), sin(i30)], 1)

/** ECOD written out from the definition: tail counts with the query as one more observation, then the three sums. */
function bruteEcod(train: number[][], query: number[][]): { terms: number[][][]; scores: number[] } {
  const n = train.length
  const d = train[0]?.length ?? 0
  const negative = Array.from({ length: d }, (_, j) => skewness(train.map((r) => r[j] as number)) < 0)
  const terms = query.map((q) =>
    Array.from({ length: d }, (_, j) => {
      const col = train.map((r) => r[j] as number)
      const z = q[j] as number
      const left = -Math.log((col.filter((v) => v <= z).length + 1) / (n + 1))
      const right = -Math.log((col.filter((v) => v >= z).length + 1) / (n + 1))
      return [left, right, negative[j] ? left : right]
    }),
  )
  const scores = terms.map((row) => Math.max(...[0, 1, 2].map((k) => row.reduce((s, t) => s + (t[k] as number), 0))))
  return { terms, scores }
}

describe('ecod', () => {
  const train = rows(mixed)
  const queries = [
    [1, -1, 0],
    [3, -5, 0.3],
    [100, -100, 5],
    [-1, 1, -5],
    [2, -2, 0.9],
  ]

  it('has the stated score on a small sample, counting the query as one more observation', () => {
    const fitted = ecod().fit({ x: [[0], [1], [2], [3], [4]] })
    const scores = flat(fitted.anomalyScores([[2], [10], [-10]]))
    expect(scores[0]).toBeCloseTo(-Math.log(4 / 6), 12)
    expect(scores[1]).toBeCloseTo(Math.log(6), 12)
    expect(scores[2]).toBeCloseTo(Math.log(6), 12)
  })

  it('matches the definition written out: the three terms per feature and the largest of the three sums', () => {
    const fitted = ecod().fit({ x: mixed })
    const { terms, scores } = bruteEcod(train, queries)
    const t = fitted.dimensionalScores(queries)
    const [left, right, skewed] = [rows(t.left), rows(t.right), rows(t.skewed)]
    for (const [r, row] of terms.entries()) {
      for (const [j, triple] of row.entries()) {
        expect(left[r]?.[j]).toBeCloseTo(triple[0] as number, 12)
        expect(right[r]?.[j]).toBeCloseTo(triple[1] as number, 12)
        expect(skewed[r]?.[j]).toBeCloseTo(triple[2] as number, 12)
      }
    }
    const got = flat(fitted.anomalyScores(queries))
    for (const [r, v] of scores.entries()) expect(got[r]).toBeCloseTo(v, 12)
  })

  it('takes the side the skewness points away from: right tail for positive skew, left for negative', () => {
    const fitted = ecod().fit({ x: mixed })
    expect(fitted.params.negativeSkew.slice(0, 2)).toEqual([false, true])
    const t = fitted.dimensionalScores([[5, -5, 0.5]])
    expect(rows(t.skewed)[0]?.[0]).toBe(rows(t.right)[0]?.[0])
    expect(rows(t.skewed)[0]?.[1]).toBe(rows(t.left)[0]?.[1])
  })

  it('scores a far row above a central one, flags it, and copod is the same estimator', () => {
    const fitted = ecod({ contamination: 0.1 }).fit({ x: mixed })
    const [centre, far] = flat(
      fitted.anomalyScores([
        [2, -3, 0],
        [1000, -1000, 9],
      ]),
    )
    expect(far).toBeGreaterThan(centre as number)
    expect(
      flat(
        fitted.predict([
          [2, -3, 0],
          [1000, -1000, 9],
        ]),
      ),
    ).toEqual([1, -1])
    expect(copod).toBe(ecod)
    // A training row is in the sample already: the lowest of five has a left tail of 1/5, not (1 + 1)/6.
    const column = ecod().fit({ x: [[0], [1], [2], [3], [4]] })
    expect(flat(column.anomalyScores([[0]], { inSample: true }))[0]).toBeCloseTo(Math.log(5), 12)
    expect(flat(column.anomalyScores([[0]]))[0]).toBeCloseTo(Math.log(3), 12)
    // A row outside the sample has an empty tail, which counts as one observation.
    expect(flat(column.anomalyScores([[-9]], { inSample: true }))[0]).toBeCloseTo(Math.log(5), 12)
    expect(flat(copod().fit({ x: mixed }).anomalyScores(queries))).toEqual(flat(fitted.anomalyScores(queries)))
  })

  it('round-trips through its parameters and refuses a wrong feature count', () => {
    const estimator = ecod()
    const fitted = estimator.fit({ x: mixed })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(flat(revived.anomalyScores(queries))).toEqual(flat(fitted.anomalyScores(queries)))
    expect(() => fitted.anomalyScores([[1, 2]])).toThrow()
    expect(() => ecod({ contamination: 0.9 }).fit({ x: mixed })).toThrow(/contamination/)
  })
})
