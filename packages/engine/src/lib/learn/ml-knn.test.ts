import { describe, expect, it } from 'vitest'
import { Generator, keyFromPath } from '../random/index.ts'
import { primalOf, toArray } from '../tensor/index.ts'
import { mlKnn } from './ml-knn.ts'

/** Points in two clouds of a plane and three labels: the first two follow the cloud, the third is noise. */
function sample(n: number, seed: number): { x: number[][]; y: number[][] } {
  const g = new Generator(keyFromPath(seed, 0))
  const noise = toArray(primalOf(g.normal([n, 2]))) as number[][]
  const coin = toArray(primalOf(g.uniform([n, 2]))) as number[][]
  const x = noise.map((row, i) => (i % 2 === 0 ? [row[0] ?? 0, row[1] ?? 0] : [(row[0] ?? 0) + 3, (row[1] ?? 0) + 3]))
  const y = x.map((_, i) => [i % 2 === 0 ? 1 : 0, i % 2 === 0 ? 0 : 1, (coin[i]?.[0] ?? 0) < 0.4 ? 1 : 0])
  return { x, y }
}

const distance = (a: readonly number[], b: readonly number[]): number => Math.hypot(...a.map((v, j) => v - (b[j] ?? 0)))

/** The nearest rows of a point, ties by index, optionally leaving one out. */
const nearest = (x: number[][], q: readonly number[], k: number, skip = -1): number[] =>
  x
    .map((row, i) => ({ i, d: distance(row, q) }))
    .filter((c) => c.i !== skip)
    .sort((a, b) => a.d - b.d || a.i - b.i)
    .slice(0, k)
    .map((c) => c.i)

/** The statistics of ML-kNN written out from the definition. */
function reference(x: number[][], y: number[][], k: number, s: number) {
  const n = x.length
  const labels = y[0]?.length ?? 0
  const counts = x.map((row, i) =>
    nearest(x, row, k, i).reduce((c, j) => c.map((v, l) => v + (y[j]?.[l] ?? 0)), new Array(labels).fill(0)),
  )
  return Array.from({ length: labels }, (_, l) => {
    const positives = y.reduce((a, row) => a + (row[l] ?? 0), 0)
    const prior = (s + positives) / (2 * s + n)
    const tally = (want: number): number[] => {
      const t = new Array(k + 1).fill(0)
      counts.forEach((c, i) => {
        if (y[i]?.[l] === want) t[c[l] ?? 0]++
      })
      const total = t.reduce((a, b) => a + b, 0)
      return t.map((v) => (s + v) / (s * (k + 1) + total))
    }
    const present = tally(1)
    const absent = tally(0)
    const posterior = present.map((p1, c) => (prior * p1) / (prior * p1 + (1 - prior) * (absent[c] ?? 1)))
    return { prior, present, absent, posterior }
  })
}

describe('mlKnn', () => {
  const { x, y } = sample(60, 5)

  it('estimates the prior, both likelihoods and the posterior as the definition says', () => {
    for (const [k, s] of [
      [3, 1],
      [7, 0.5],
    ] as const) {
      const fitted = mlKnn({ k, smoothing: s }).fit({ x, y })
      const expected = reference(x, y, k, s)
      expected.forEach((e, l) => {
        expect(fitted.params.prior[l]).toBeCloseTo(e.prior, 12)
        e.present.forEach((v, c) => {
          expect(fitted.params.present[l]?.[c]).toBeCloseTo(v, 12)
          expect(fitted.params.absent[l]?.[c]).toBeCloseTo(e.absent[c] ?? 0, 12)
          expect(fitted.params.posterior[l]?.[c]).toBeCloseTo(e.posterior[c] ?? 0, 12)
        })
        expect(fitted.params.present[l]?.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
        expect(fitted.params.absent[l]?.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
      })
    }
  })

  it('reads the posterior at the neighbour count of each query, and thresholds it', () => {
    const k = 5
    const fitted = mlKnn({ k }).fit({ x, y })
    const queries = [
      [0.2, -0.1],
      [3.1, 2.8],
      [1.5, 1.5],
      [-2, 0],
    ]
    const counts = toArray(fitted.neighbourCounts(queries)) as number[][]
    const proba = toArray(fitted.predictProba(queries)) as number[][]
    const predicted = toArray(fitted.predict(queries)) as number[][]
    const expected = reference(x, y, k, 1)
    queries.forEach((q, r) => {
      const hits = nearest(x, q, k)
      expected.forEach((e, l) => {
        const c = hits.reduce((a, j) => a + (y[j]?.[l] ?? 0), 0)
        expect(counts[r]?.[l]).toBe(c)
        expect(proba[r]?.[l]).toBeCloseTo(e.posterior[c] ?? 0, 12)
        expect(predicted[r]?.[l]).toBe((e.posterior[c] ?? 0) >= 0.5 ? 1 : 0)
      })
    })
  })

  it('learns the planted structure: the two labels that follow the cloud, and a noise label near its rate', () => {
    const train = sample(200, 7)
    const test = sample(60, 8)
    const fitted = mlKnn({ k: 10 }).fit(train)
    const predicted = toArray(fitted.predict(test.x)) as number[][]
    const first = predicted.filter((row, i) => row[0] === test.y[i]?.[0] && row[1] === test.y[i]?.[1]).length
    expect(first / predicted.length).toBeGreaterThan(0.9)
    // The label that is independent of the position has a posterior near its rate (0.4) at every count.
    const posterior = (fitted.params.posterior[2] ?? []).slice(0, 8)
    for (const v of posterior) expect(v).toBeGreaterThan(0.15)
    for (const v of posterior) expect(v).toBeLessThan(0.7)
    expect(fitted.params.prior[2]).toBeCloseTo(0.4, 1)
  })

  it('takes the metric and the threshold', () => {
    // From the origin the first row is nearer by the Euclidean metric and the second by the city-block metric.
    const rows = [
      [1.2, 1.2],
      [2, 0],
      [6, 6],
      [6.1, 6],
      [6, 6.2],
      [5.9, 6],
    ]
    const labels = [[0], [1], [0], [0], [0], [0]]
    const euclid = mlKnn({ k: 1 }).fit({ x: rows, y: labels })
    const block = mlKnn({ k: 1, metric: 'cityblock' }).fit({ x: rows, y: labels })
    const q = [[0, 0]]
    expect(toArray(euclid.neighbourCounts(q))).toEqual([[0]])
    expect(toArray(block.neighbourCounts(q))).toEqual([[1]])
    const all = mlKnn({ k: 1, threshold: 0 }).fit({ x: rows, y: labels })
    expect(toArray(all.predict(q))).toEqual([[1]])
    const none = mlKnn({ k: 1, threshold: 1 }).fit({ x: rows, y: labels })
    expect(toArray(none.predict(q))).toEqual([[0]])
  })

  it('scores the subset accuracy, revives from its parameters, and fits on fewer rows than k', () => {
    const fitted = mlKnn({ k: 5 }).fit({ x, y })
    const predicted = toArray(fitted.predict(x)) as number[][]
    const exact = predicted.filter((row, i) => row.every((v, l) => v === y[i]?.[l])).length / x.length
    expect(fitted.score({ x, y })).toBeCloseTo(exact, 12)
    const again = mlKnn({ k: 5 }).revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toArray(again.predictProba(x))).toEqual(toArray(fitted.predictProba(x)))
    const tiny = mlKnn({ k: 5 }).fit({ x: [[0], [1], [2]], y: [[1], [0], [1]] })
    expect((toArray(tiny.predictProba([[0.5]])) as number[][])[0]?.[0]).toBeGreaterThan(0)
  })

  it('is on the iterative base: a row per step, the first at the start, so fittedAt(t) holds t + 1 rows', () => {
    const est = mlKnn({ k: 3 })
    const session = est.session({ x: x.slice(0, 20), y: y.slice(0, 20) }, { steps: 20, mode: 'eager' })
    const early = session.fittedAt(8)
    expect(early.params.x.length).toBe(9)
    expect(session.fittedAt(19).params.x.length).toBe(20)
  })

  it('refuses labels that are not 0 or 1, no labels, a wrong width, and bad knobs', () => {
    expect(() => mlKnn().fit({ x: [[0], [1]], y: [[2], [0]] })).toThrow(/0 or 1/)
    expect(() => mlKnn().fit({ x: [[0], [1]] })).toThrow(/label matrix/)
    const fitted = mlKnn({ k: 3 }).fit({ x, y })
    expect(() => fitted.predict([[1, 2, 3]])).toThrow(/2 features/)
    expect(() => mlKnn({ k: 0 }).fit({ x, y })).toThrow(/k must/)
    expect(() => mlKnn({ smoothing: 0 }).fit({ x, y })).toThrow(/smoothing/)
    expect(() => mlKnn({ threshold: 2 }).fit({ x, y })).toThrow(/threshold/)
  })
})
