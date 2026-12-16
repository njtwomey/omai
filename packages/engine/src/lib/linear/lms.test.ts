import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { metricSeries, runAlgorithm } from '../trace/index.ts'
import { designOf, leastMedianOfSquares, lmsAlgorithm, lmsScale, shortestHalf } from './index.ts'

// y = 1 + 2 x with a small deterministic wobble; rows 0, 1 (high leverage) and 9, 10 are ruined.
const n = 14
const x = Array.from({ length: n }, (_, i) => [i / 2])
const clean = x.map(([v], i) => 1 + 2 * (v ?? 0) + 0.1 * Math.sin(3 * i))
const y = clean.map((v, i) => ([0, 1].includes(i) ? v + 15 : [9, 10].includes(i) ? v - 12 : v))

/** The h-th smallest squared residual of a line with a given slope after the best intercept (shortest half), by brute force. */
function objectiveOfSlope(slope: number, h: number): number {
  const r = y.map((v, i) => v - slope * (x[i]?.[0] ?? 0)).sort((a, b) => a - b)
  let best = Number.POSITIVE_INFINITY
  for (let i = 0; i + h <= r.length; i++) best = Math.min(best, ((r[i + h - 1] as number) - (r[i] as number)) / 2)
  return best ** 2
}

describe('shortestHalf', () => {
  it('matches a brute-force sweep over every window of h sorted values', () => {
    const values = [3.1, -2, 0.4, 7, 0.5, 0.45, -8, 0.6, 2.2, 0.52]
    for (const h of [2, 3, 6, 10]) {
      const sorted = [...values].sort((a, b) => a - b)
      const spans = sorted.slice(0, values.length - h + 1).map((v, i) => (sorted[i + h - 1] as number) - v)
      const w = shortestHalf(values, h)
      expect(w.halfWidth).toBeCloseTo(Math.min(...spans) / 2, 12)
      expect(w.upper - w.lower).toBeCloseTo(Math.min(...spans), 12)
      expect(w.centre).toBeCloseTo((w.lower + w.upper) / 2, 12)
    }
  })

  it('holds more than half by default and ignores wild values', () => {
    const w = shortestHalf([1, 1.3, 0.9, 1.1, 40, -35, 1.05])
    expect(w.centre).toBeCloseTo(1, 12)
    expect(w.halfWidth).toBeCloseTo(0.1, 12)
  })

  it('refuses an h that is not between 1 and the number of values', () => {
    expect(() => shortestHalf([1, 2, 3], 0)).toThrow(/between 1/)
    expect(() => shortestHalf([1, 2, 3], 4)).toThrow(/between 1/)
    expect(() => shortestHalf([])).toThrow(/between 1/)
  })
})

describe('least median of squares', () => {
  it('resists four ruined rows where least squares does not, and recovers the line', () => {
    const f = leastMedianOfSquares({ starts: 100, batch: 20 }).fit({ x, y }, { key: key(0) })
    expect(f.params.coef[0]).toBeCloseTo(2, 1)
    expect(f.params.intercept).toBeCloseTo(1, 0)
    for (const bad of [0, 1, 9, 10]) expect(f.params.subset).not.toContain(bad)
    expect(f.params.subset).toHaveLength(Math.floor((n + 2 + 1) / 2))
  })

  it('finds the exact optimum over the slopes of every pair of rows, with the intercept at the shortest half', () => {
    const h = Math.floor((n + 2) / 2) + 0
    const slopes: number[] = []
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++)
        slopes.push(((y[j] as number) - (y[i] as number)) / ((x[j]?.[0] ?? 0) - (x[i]?.[0] ?? 0)))
    const best = Math.min(...slopes.map((s) => objectiveOfSlope(s, h)))
    const f = leastMedianOfSquares({ h, starts: 400, batch: 100 }).fit({ x, y }, { key: key(3) })
    // 91 pairs and 400 draws: every pair is met, and the search takes the best of them.
    expect(f.params.objective).toBeCloseTo(best, 12)
  })

  it('never does worse than least squares, and never worse with more starts', () => {
    const few = leastMedianOfSquares({ starts: 5, batch: 5 }).fit({ x, y }, { key: key(1) })
    const many = leastMedianOfSquares({ starts: 100, batch: 5 }).fit({ x, y }, { key: key(1) })
    expect(many.params.objective).toBeLessThanOrEqual(few.params.objective)
    const meanY = y.reduce((a, v) => a + v, 0) / n
    const meanX = x.reduce((a, [v]) => a + (v ?? 0), 0) / n
    const slope =
      x.reduce((a, [v], i) => a + ((v ?? 0) - meanX) * ((y[i] as number) - meanY), 0) /
      x.reduce((a, [v]) => a + ((v ?? 0) - meanX) ** 2, 0)
    expect(few.params.objective).toBeLessThanOrEqual(objectiveOfSlope(slope, Math.floor((n + 3) / 2)) + 1e-12)
  })

  it('is equivariant: scaling the targets scales the fit and the scale, with the same key', () => {
    const a = leastMedianOfSquares({ starts: 60 }).fit({ x, y }, { key: key(2) })
    const b = leastMedianOfSquares({ starts: 60 }).fit({ x, y: y.map((v) => 3 * v + 5) }, { key: key(2) })
    expect(b.params.coef[0]).toBeCloseTo(3 * (a.params.coef[0] as number), 8)
    expect(b.params.intercept).toBeCloseTo(3 * a.params.intercept + 5, 8)
    expect(b.params.scale).toBeCloseTo(3 * a.params.scale, 8)
  })

  it('reweighting drops the ruined rows and gives a scale near the wobble', () => {
    const f = leastMedianOfSquares({ starts: 100, batch: 50, reweight: { cutoff: 2.5 } }).fit({ x, y }, { key: key(0) })
    for (const bad of [0, 1, 9, 10]) expect(f.params.inliers[bad]).toBe(false)
    expect(f.params.inliers.filter(Boolean).length).toBeGreaterThanOrEqual(8)
    expect(f.params.coef[0]).toBeCloseTo(2, 1)
    expect(f.params.scale).toBeLessThan(0.3)
    expect(f.params.scale).toBeLessThan(f.params.raw.scale * 3)
  })

  it('records the best objective, which only falls, and the starts tried, one batch per step', () => {
    const model = leastMedianOfSquares({ starts: 60, batch: 10 }).withObservables({
      fit: { 'solver/objective': true, 'solver/tried': true },
    })
    const f = model.fit({ x, y }, { key: key(0) })
    const objective = metricSeries(f.run, 'solver/objective').values
    const tried = metricSeries(f.run, 'solver/tried').values
    objective.slice(1).forEach((v, i) => {
      expect(v).toBeLessThanOrEqual(objective[i] as number)
    })
    expect(tried.at(-1)).toBe(60)
    expect(f.params.tried).toBe(60)
  })

  it('works without an intercept: the objective is then the h-th smallest squared residual of the line through the origin', () => {
    const through = x.map(([v]) => [(v ?? 0) + 1])
    const targets = through.map(([v], i) => 2 * (v ?? 0) + (i === 3 ? 40 : 0))
    const f = leastMedianOfSquares({ starts: 60, fitIntercept: false }).fit({ x: through, y: targets }, { key: key(0) })
    expect(f.params.intercept).toBe(0)
    expect(f.params.coef[0]).toBeCloseTo(2, 8)
    expect(f.params.objective).toBeLessThan(1e-12)
  })

  it('runs as an algorithm and refuses an h outside the allowed range', () => {
    const design = designOf({ x, y }, 'demo')
    const s = runAlgorithm(lmsAlgorithm(design, { starts: 40 }, key(0)), { maxSteps: 10 }).state
    expect(s.tried).toBe(40)
    expect(() => lmsAlgorithm(design, { h: 1 })).toThrow(/between 2 and 14/)
    expect(() => lmsAlgorithm(design, { h: 15 })).toThrow(/between 2 and 14/)
  })

  it('has a scale that is the normal-consistent median residual', () => {
    expect(lmsScale(1, 50, 100, 2)).toBeCloseTo((1 / 0.6744897501960817) * (1 + 5 / 98), 10)
    expect(lmsScale(4, 50, 100, 2)).toBeCloseTo(2 * lmsScale(1, 50, 100, 2), 12)
  })
})
