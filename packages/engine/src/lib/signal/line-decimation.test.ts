import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { add, arange, cumsum, mul, sin, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { lttb, lttbAlgorithm, minMaxDecimate } from './line-decimation.ts'

/** A random walk with a sine, on a slightly irregular grid: no ties in the triangle areas. */
function line(n: number, seed: number): { x: number[]; y: number[] } {
  const steps = normal(key(seed), [n])
  const x = toFlat(add(arange(n), mul(sin(arange(n)), 0.2)))
  const y = toFlat(add(cumsum(mul(steps, 0.3)), mul(sin(mul(arange(n), 0.07)), 2)))
  return { x, y }
}

/** The reference: the point by point implementation of Steinarsson's algorithm, with scalar loops. */
function lttbReference(xs: number[], ys: number[], threshold: number): number[] {
  const n = xs.length
  const every = (n - 2) / (threshold - 2)
  const kept = [0]
  let a = 0
  for (let b = 0; b < threshold - 2; b++) {
    const nextStart = Math.floor((b + 1) * every) + 1
    const nextEnd = Math.min(Math.floor((b + 2) * every) + 1, n)
    let ax = 0
    let ay = 0
    for (let i = nextStart; i < nextEnd; i++) {
      ax += xs[i] as number
      ay += ys[i] as number
    }
    ax /= nextEnd - nextStart
    ay /= nextEnd - nextStart
    let best = Math.floor(b * every) + 1
    let bestArea = -1
    for (let i = Math.floor(b * every) + 1; i < Math.floor((b + 1) * every) + 1; i++) {
      const area = Math.abs(
        ((xs[a] as number) - ax) * ((ys[i] as number) - (ys[a] as number)) -
          ((xs[a] as number) - (xs[i] as number)) * (ay - (ys[a] as number)),
      )
      if (area > bestArea) {
        bestArea = area
        best = i
      }
    }
    kept.push(best)
    a = best
  }
  kept.push(n - 1)
  return kept
}

/** The reference of min-max decimation: the lowest and highest point of each bucket, first of each on a tie. */
function minMaxReference(ys: number[], buckets: number): number[] {
  const n = ys.length
  const keep = new Set<number>([0, n - 1])
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor((b * n) / buckets)
    const end = Math.floor(((b + 1) * n) / buckets)
    let lo = start
    let hi = start
    for (let i = start; i < end; i++) {
      if ((ys[i] as number) < (ys[lo] as number)) lo = i
      if ((ys[i] as number) > (ys[hi] as number)) hi = i
    }
    keep.add(lo)
    keep.add(hi)
  }
  return [...keep].sort((p, q) => p - q)
}

describe('lttb', () => {
  it('keeps the points of the reference implementation', () => {
    for (const [n, threshold, seed] of [
      [100, 10, 1],
      [1000, 100, 2],
      [257, 31, 3],
      [50, 49, 4],
      [20, 3, 5],
    ] as const) {
      const { x, y } = line(n, seed)
      expect(toFlat(lttb(x, y, threshold).index), `n ${n} to ${threshold}`).toEqual(lttbReference(x, y, threshold))
    }
  })

  it('keeps the first and last points, one point per bucket, in order', () => {
    const { x, y } = line(500, 7)
    const out = lttb(x, y, 40)
    const index = toFlat(out.index)
    const edges = toFlat(out.edges)
    expect(index.length).toBe(40)
    expect(index[0]).toBe(0)
    expect(index[39]).toBe(499)
    expect(edges.length).toBe(39)
    expect(edges[0]).toBe(1)
    expect(edges[38]).toBe(499)
    for (let b = 0; b < 38; b++) {
      const kept = index[b + 1] as number
      expect(kept).toBeGreaterThanOrEqual(edges[b] as number)
      expect(kept).toBeLessThan(edges[b + 1] as number)
    }
    expect(toFlat(out.x)).toEqual(index.map((i) => x[i]))
    expect(toFlat(out.y)).toEqual(index.map((i) => y[i]))
  })

  it('keeps a spike that taking every k-th point loses', () => {
    const x = toFlat(arange(1000))
    const y = x.map((v) => (v === 503 ? 50 : Math.sin(v / 40)))
    expect(toFlat(lttb(x, y, 50).index)).toContain(503)
    expect(toFlat(lttb(x, y, 50).y)).toContain(50)
  })

  it('keeps the whole line when the threshold is its length or more', () => {
    const { x, y } = line(12, 9)
    expect(toFlat(lttb(x, y, 12).index)).toEqual(toFlat(arange(12)))
    expect(toFlat(lttb(x, y, 50).index)).toEqual(toFlat(arange(12)))
  })

  it('refuses a threshold below 3 or fractional, values that are not finite, a decreasing x and mismatched lengths', () => {
    const { x, y } = line(30, 1)
    expect(() => lttb(x, y, 2)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => lttb(x, y, 4.5)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() =>
      lttb(
        x,
        y.map((v, i) => (i === 3 ? Number.NaN : v)),
        5,
      ),
    ).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => lttb(x.slice().reverse(), y, 5)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => lttb(x, y.slice(1), 5)).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => lttbAlgorithm(x, y, 30)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})

describe('lttbAlgorithm', () => {
  it('keeps one more point at each step, and the triangle of a step is the one the point was chosen from', () => {
    const x = toFlat(arange(10))
    const y = [0, 0, 0, 0, 9, 0, 0, 0, 0, 0]
    const algorithm = lttbAlgorithm(x, y, 4)
    const first = runAlgorithm(algorithm, { maxSteps: 1 }).state
    expect(toFlat(first.kept)).toEqual([0, 4])
    expect(first.bucket).toBe(1)
    expect(first.size).toBe(4)
    // The previous point (0, 0), the point chosen (4, 9) and the mean of the next bucket, points 5 to 8: (6.5, 0).
    expect(toFlat(first.triangle)).toEqual([0, 0, 4, 9, 6.5, 0])
    expect(first.area).toBeCloseTo(0.5 * 6.5 * 9, 12)
    const whole = runAlgorithm(algorithm, { maxSteps: 10 })
    expect(whole.status).toBe('completed')
    expect(toFlat(whole.state.kept)).toEqual([0, 4, 5, 9])
  })

  it('is the same function whether run whole or resumed from its state', () => {
    const { x, y } = line(200, 11)
    const algorithm = lttbAlgorithm(x, y, 20)
    const part = runAlgorithm(algorithm, { maxSteps: 7 }).state
    const revived = (algorithm.deserialise as NonNullable<typeof algorithm.deserialise>)(
      (algorithm.serialise as NonNullable<typeof algorithm.serialise>)(part),
    )
    expect(toFlat(revived.kept)).toEqual(toFlat(part.kept))
    expect(revived.bucket).toBe(7)
  })
})

describe('minMaxDecimate', () => {
  it('keeps the points of the reference implementation', () => {
    for (const [n, buckets, seed] of [
      [100, 10, 21],
      [1000, 50, 22],
      [257, 13, 23],
      [31, 12, 24],
    ] as const) {
      const { x, y } = line(n, seed)
      expect(toFlat(minMaxDecimate(x, y, buckets).index), `n ${n} buckets ${buckets}`).toEqual(
        minMaxReference(y, buckets),
      )
    }
  })

  it('keeps the highest and lowest points of the line and at most 2 buckets + 2 points', () => {
    const { x, y } = line(600, 31)
    const out = minMaxDecimate(x, y, 30)
    const kept = toFlat(out.y)
    expect(Math.max(...kept)).toBe(Math.max(...y))
    expect(Math.min(...kept)).toBe(Math.min(...y))
    expect(kept.length).toBeLessThanOrEqual(62)
    expect(toFlat(out.edges).length).toBe(31)
    const index = toFlat(out.index)
    expect(index.every((v, i) => i === 0 || v > (index[i - 1] as number))).toBe(true)
  })

  it('keeps a short line whole and refuses a bad bucket count', () => {
    const { x, y } = line(10, 5)
    expect(toFlat(minMaxDecimate(x, y, 4).index)).toEqual(toFlat(arange(10)))
    expect(() => minMaxDecimate(x, y, 0)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => minMaxDecimate(x, y, 2.5)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
