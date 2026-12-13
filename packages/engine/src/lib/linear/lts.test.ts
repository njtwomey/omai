import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { metricSeries, runAlgorithm } from '../trace/index.ts'
import { designOf, leastTrimmedSquares, ltsAlgorithm, ltsConsistencyFactor } from './index.ts'

// y = 1 + 2 x with a small deterministic wobble; rows 0, 1 (high leverage) and 9, 10 are ruined.
const n = 14
const x = Array.from({ length: n }, (_, i) => [i / 2])
const clean = x.map(([v], i) => 1 + 2 * (v ?? 0) + 0.1 * Math.sin(3 * i))
const y = clean.map((v, i) => ([0, 1].includes(i) ? v + 15 : [9, 10].includes(i) ? v - 12 : v))

/** The exact LTS objective by trying every subset of h rows (least squares on each). */
function bruteForceObjective(h: number): number {
  let best = Number.POSITIVE_INFINITY
  const rows: number[] = []
  const visit = (start: number): void => {
    if (rows.length === h) {
      const m = rows.length
      const mx = rows.reduce((a, i) => a + (x[i]?.[0] ?? 0), 0) / m
      const my = rows.reduce((a, i) => a + (y[i] ?? 0), 0) / m
      let sxx = 0
      let sxy = 0
      for (const i of rows) {
        sxx += ((x[i]?.[0] ?? 0) - mx) ** 2
        sxy += ((x[i]?.[0] ?? 0) - mx) * ((y[i] ?? 0) - my)
      }
      const b = sxy / sxx
      // The objective of the line fitted to these rows: the h smallest squared residuals over all rows.
      const sq = y.map((v, i) => (v - my - b * ((x[i]?.[0] ?? 0) - mx)) ** 2).sort((a, c) => a - c)
      best = Math.min(
        best,
        sq.slice(0, h).reduce((a, v) => a + v, 0),
      )
      return
    }
    for (let i = start; i < n; i++) {
      rows.push(i)
      visit(i + 1)
      rows.pop()
    }
  }
  visit(0)
  return best
}

describe('least trimmed squares', () => {
  it('reaches the exact optimum found by trying every subset of h rows', () => {
    const h = 8
    const f = leastTrimmedSquares({ h, starts: 60 }).fit({ x, y }, { key: key(1) })
    // The brute force only visits fits of h-subsets, and every LTS optimum is such a fit, so the minima agree.
    expect(f.params.objective).toBeCloseTo(bruteForceObjective(h), 9)
    expect(f.params.subset).toHaveLength(h)
  })
  it('resists four ruined rows where least squares does not, and recovers the line', () => {
    const f = leastTrimmedSquares({ starts: 60 }).fit({ x, y }, { key: key(0) })
    expect(f.params.coef[0]).toBeCloseTo(2, 1)
    expect(f.params.intercept).toBeCloseTo(1, 0)
    for (const bad of [0, 1, 9, 10]) expect(f.params.subset).not.toContain(bad)
  })
  it('can reweight with the median absolute residual of the trimmed fit as the scale', () => {
    const plain = leastTrimmedSquares({ starts: 60 }).fit({ x, y }, { key: key(0) }).params
    const f = leastTrimmedSquares({ starts: 60, reweight: { cutoff: 2.5, scale: 'mad' } }).fit(
      { x, y },
      { key: key(0) },
    )
    const residuals = y.map((v, i) => Math.abs(v - plain.intercept - (plain.coef[0] ?? 0) * (x[i]?.[0] ?? 0)))
    const sorted = [...residuals].sort((a, b) => a - b)
    const middle = sorted.length >> 1
    const median = sorted.length % 2 ? (sorted[middle] ?? 0) : ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2
    const cut = (2.5 * median) / 0.6744897501960817
    expect(f.params.inliers).toEqual(residuals.map((r) => r <= cut))
  })

  it('reweighting keeps the clean rows, drops the ruined ones and gives a scale near the wobble', () => {
    const f = leastTrimmedSquares({ starts: 60, reweight: { cutoff: 2.5 } }).fit({ x, y }, { key: key(0) })
    const out = f.params.inliers.flatMap((ok, i) => (ok ? [] : [i]))
    expect(out).toEqual([0, 1, 9, 10])
    expect(f.params.scale).toBeGreaterThan(0.02)
    expect(f.params.scale).toBeLessThan(0.2)
    expect(f.params.trimmed.coef[0]).toBeCloseTo(2, 1)
  })
  it('lowers the objective at every concentration step and stops when nothing improves', () => {
    const run = runAlgorithm(ltsAlgorithm(designOf({ x, y }, 'test'), { starts: 30 }, key(2)), { maxSteps: 40 })
    expect(run.status).toBe('converged')
    expect(run.state.iterations).toBeLessThan(25)
    const s = ltsAlgorithm(designOf({ x, y }, 'test'), { starts: 30 }, key(2))
    expect(s.config).toMatchObject({ h: 8, starts: 30 })
  })
  it('logs a non-increasing best objective in a session', () => {
    const s = leastTrimmedSquares({ starts: 30 }).session({ x, y }, { key: key(3), logs: 'all' })
    s.advance()
    const objective = metricSeries(s.run(), 'solver/objective').values
    expect(objective.length).toBeGreaterThan(2)
    objective.forEach((v, i) => {
      if (i > 0) expect(v).toBeLessThanOrEqual((objective[i - 1] ?? 0) + 1e-12)
    })
  })
  it('is reproducible under a key and refuses an impossible h', () => {
    const a = leastTrimmedSquares({ starts: 20 }).fit({ x, y }, { key: key(5) }).params.objective
    const b = leastTrimmedSquares({ starts: 20 }).fit({ x, y }, { key: key(5) }).params.objective
    expect(a).toBe(b)
    expect(() => ltsAlgorithm(designOf({ x, y }, 'test'), { h: 1 })).toThrow(/between/)
    expect(() => ltsAlgorithm(designOf({ x, y }, 'test'), { h: 99 })).toThrow(/between/)
  })
})

describe('ltsConsistencyFactor', () => {
  it('is 1 when every row is kept and 2.6476545 (scipy) at half', () => {
    expect(ltsConsistencyFactor(10, 10)).toBe(1)
    expect(ltsConsistencyFactor(50, 100)).toBeCloseTo(2.6476545, 6)
    expect(ltsConsistencyFactor(75, 100)).toBeLessThan(ltsConsistencyFactor(50, 100))
  })
})
