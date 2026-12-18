import { describe, expect, it } from 'vitest'
import { multivariateNormal as draws, key } from '../random/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { anomalyTypes } from './types.ts'

const rows = (t: unknown): number[][] => toArray(t as Tensor) as number[][]
const correlation = (x: number[][]): number => {
  const [a, b] = [x.map((r) => r[0] ?? 0), x.map((r) => r[1] ?? 0)]
  const centre = (v: number[]): number[] => {
    const mean = v.reduce((s, u) => s + u, 0) / v.length
    return v.map((u) => u - mean)
  }
  const [u, v] = [centre(a), centre(b)]
  const dot = (p: number[], q: number[]): number => p.reduce((s, x, i) => s + x * (q[i] ?? 0), 0)
  return dot(u, v) / Math.sqrt(dot(u, u) * dot(v, v))
}

const correlated = {
  weights: [1],
  means: [[0, 0]],
  covariances: [
    [
      [1, 0.8],
      [0.8, 1],
    ],
  ],
}
const log2pi = Math.log(2 * Math.PI)

describe('anomalyTypes', () => {
  it('scores local anomalies by the exact likelihood ratio', () => {
    const d = anomalyTypes(
      {
        weights: [1],
        means: [[0, 0]],
        covariances: [
          [
            [1, 0],
            [0, 1],
          ],
        ],
      },
      { type: 'local', n: 2000, contamination: 0.2, key: key(1) },
    )
    const x = rows(d.data.x)
    const ratio = toFlat(d.truth.logRatio?.(d.data.x) as Tensor)
    for (const i of [0, 700, 1999]) {
      const square = (x[i]?.[0] ?? 0) ** 2 + (x[i]?.[1] ?? 0) ** 2
      expect(ratio[i]).toBeCloseTo(-Math.log(5) + 0.4 * square, 10)
    }
    const spread = x.slice(1600).reduce((s, r) => s + (r[0] ?? 0) ** 2, 0) / 400
    expect(spread).toBeGreaterThan(4)
    expect(spread).toBeLessThan(6)
  })

  it('breaks the correlation and keeps the marginals for dependency anomalies', () => {
    const d = anomalyTypes(correlated, { type: 'dependency', n: 4000, contamination: 0.5, key: key(2) })
    const x = rows(d.data.x)
    expect(correlation(x.slice(0, 2000))).toBeGreaterThan(0.76)
    expect(Math.abs(correlation(x.slice(2000)))).toBeLessThan(0.08)
    const [a = 0, b = 0] = x[0] ?? []
    const independent = -log2pi - (a * a + b * b) / 2
    const joint = -log2pi - 0.5 * Math.log(0.36) - (a * a - 1.6 * a * b + b * b) / 0.72
    expect(toFlat(d.truth.logRatio?.(d.data.x) as Tensor)[0]).toBeCloseTo(independent - joint, 10)
  })

  it('fills a stretched box with global anomalies and moves clustered ones away', () => {
    const global = anomalyTypes(correlated, { type: 'global', n: 600, contamination: 0.25, key: key(3) })
    const x = rows(global.data.x)
    const usual = x.slice(0, 450).map((r) => r[0] ?? 0)
    for (const r of x.slice(450)) expect(r[0]).toBeGreaterThanOrEqual(1.1 * Math.min(...usual))
    for (const r of x.slice(450)) expect(r[0]).toBeLessThanOrEqual(1.1 * Math.max(...usual))
    expect(toFlat(global.truth.logRatio?.(tensor([[100, 0]])) as Tensor)[0]).toBe(Number.NEGATIVE_INFINITY)
    expect(toArray(global.truth.posterior?.(tensor([[100, 0]])) as Tensor)).toEqual([[1, 0]])
    const moved = anomalyTypes(
      {
        weights: [1],
        means: [[2, 1]],
        covariances: [
          [
            [0.1, 0],
            [0, 0.1],
          ],
        ],
      },
      { type: 'clustered', n: 200, contamination: 0.2, key: key(4) },
    )
    for (const r of rows(moved.data.x).slice(160)) expect(Math.abs((r[0] ?? 0) - 10)).toBeLessThan(2)
  })

  it('has a posterior that matches how often rows are anomalies', () => {
    const d = anomalyTypes(correlated, { type: 'local', n: 4000, contamination: 0.3, key: key(5) })
    const p = (toArray(d.truth.posterior?.(d.data.x) as Tensor) as number[][]).map((r) => r[1] ?? 0)
    const y = toFlat(d.data.y)
    const sure = p.map((v, i) => [v, y[i] ?? 0] as const).filter(([v]) => v > 0.7)
    const unsure = p.map((v, i) => [v, y[i] ?? 0] as const).filter(([v]) => v < 0.2)
    const share = (list: (readonly [number, number])[]): number => list.reduce((s, [, l]) => s + l, 0) / list.length
    expect(share(sure)).toBeGreaterThan(0.75)
    expect(share(unsure)).toBeLessThan(0.2)
  })

  it('fits a mixture to rows first, with the components that BIC prefers', () => {
    const unit = [
      [1, 0],
      [0, 1],
    ]
    const near = draws(key(6), [0, 0], unit, 150) as Tensor
    const far = draws(key(7), [9, 9], unit, 150) as Tensor
    const data = rows(near).concat(rows(far))
    const d = anomalyTypes(data, { type: 'local', n: 100, maxComponents: 3, key: key(8) })
    const fitted = (d.truth.extra as { mixture: { weights: number[] } }).mixture
    expect(fitted.weights).toHaveLength(2)
    expect(d.data.classes).toEqual(['normal', 'anomaly'])
  })
})
