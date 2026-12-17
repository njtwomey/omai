import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { expectile } from './expectile.ts'

// The reference route: iteratively reweighted means, the fixed point of m = sum c x / sum c with c = w |tau - 1(x < m)|.
function reweighted(xs: readonly number[], ws: readonly number[], tau: number): number {
  let total = 0
  let sum = 0
  for (const [i, x] of xs.entries()) {
    total += ws[i] ?? 0
    sum += (ws[i] ?? 0) * x
  }
  let m = sum / total
  for (let it = 0; it < 500; it++) {
    let num = 0
    let den = 0
    for (const [i, x] of xs.entries()) {
      const c = (ws[i] ?? 0) * (x > m ? tau : 1 - tau)
      num += c * x
      den += c
    }
    const next = num / den
    if (Math.abs(next - m) < 1e-14 * (1 + Math.abs(m))) return next
    m = next
  }
  return m
}

// The balance condition the expectile satisfies: tau sum w (x - m)+ = (1 - tau) sum w (m - x)+.
function balance(xs: readonly number[], ws: readonly number[], tau: number, m: number): number {
  let above = 0
  let below = 0
  for (const [i, x] of xs.entries()) {
    above += (ws[i] ?? 0) * Math.max(x - m, 0)
    below += (ws[i] ?? 0) * Math.max(m - x, 0)
  }
  return tau * above - (1 - tau) * below
}

describe('expectile known answers', () => {
  it('is the weighted mean at tau = 1/2', () => {
    expect(expectile([1, 2, 3, 4], 0.5)).toBeCloseTo(2.5, 14)
    expect(expectile([1, 2, 6], 0.5, { weights: [1, 1, 2] })).toBeCloseTo(3.75, 14)
  })

  it('solves the balance of two points in closed form', () => {
    // tau (b - m) = (1 - tau)(m - a) gives m = tau b + (1 - tau) a
    expect(expectile([0, 10], 0.75)).toBeCloseTo(7.5, 14)
    expect(expectile([2, 6], 0.1)).toBeCloseTo(0.1 * 6 + 0.9 * 2, 14)
  })

  it('ignores the points of weight zero', () => {
    expect(expectile([1, 2, 3], 0.9, { weights: [1, 0, 1] })).toBeCloseTo(2.8, 14)
    expect(expectile([1, 100, 3], 0.9, { weights: [1, 0, 1] })).toBeCloseTo(2.8, 14)
  })

  it('is the constant of a constant sample, and moves towards the maximum as tau grows', () => {
    expect(expectile([4, 4, 4], 0.3)).toBe(4)
    const levels = [0.05, 0.25, 0.5, 0.75, 0.95].map((tau) => expectile([1, 2, 3, 10], tau))
    for (let i = 1; i < levels.length; i++) expect(levels[i]).toBeGreaterThan(levels[i - 1] ?? 0)
    expect(levels[0]).toBeGreaterThan(1)
    expect(levels[4]).toBeLessThan(10)
  })

  it('reduces along an axis, one expectile per row or column', () => {
    const table = [
      [1, 2, 3],
      [10, 0, 5],
    ]
    const rows = expectile(table, 0.3, { axis: 1 })
    expect(Array.from(rows.data)).toEqual([expectile([1, 2, 3], 0.3), expectile([10, 0, 5], 0.3)])
    const columns = expectile(table, 0.3, { axis: 0 })
    expect(Array.from(columns.data)).toEqual(
      [0, 1, 2].map((j) => expectile([table[0]?.[j] ?? 0, table[1]?.[j] ?? 0], 0.3)),
    )
    expect(expectile(table, 0.3, { axis: -1 }).shape).toEqual([2])
    // all the values as one sample without an axis
    expect(expectile(table, 0.3)).toBeCloseTo(expectile([1, 2, 3, 10, 0, 5], 0.3), 14)
  })

  it('gives NaN for a NaN in the sample, for no weight and for no values', () => {
    expect(expectile([1, Number.NaN, 3], 0.5)).toBeNaN()
    // An infinity with weight is the expectile, as the limit of a value that grows without bound.
    expect(expectile([1, Number.NEGATIVE_INFINITY, 3], 0.9)).toBe(Number.NEGATIVE_INFINITY)
    expect(expectile([1, Number.POSITIVE_INFINITY], 0.1)).toBe(Number.POSITIVE_INFINITY)
    expect(expectile([Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY], 0.5)).toBeNaN()
    expect(expectile([1, Number.NaN, Number.POSITIVE_INFINITY], 0.5)).toBeNaN()
    // One of weight zero counts for nothing.
    expect(expectile([1, Number.NEGATIVE_INFINITY, 3], 0.9, { weights: [1, 0, 1] })).toBeCloseTo(2.8, 14)
    expect(expectile([Number.POSITIVE_INFINITY, 1, 3], 0.9, { weights: [0, 1, 1] })).toBeCloseTo(2.8, 14)
    expect(expectile([1, 2], 0.5, { weights: [0, 0] })).toBeNaN()
    expect(expectile([], 0.5)).toBeNaN()
    const rows = expectile(
      [
        [1, 2],
        [3, 4],
      ],
      0.5,
      {
        axis: 1,
        weights: [
          [1, 1],
          [0, 0],
        ],
      },
    )
    expect(rows.data[0]).toBe(1.5)
    expect(rows.data[1]).toBeNaN()
  })

  it('rejects a level outside (0, 1), negative weights, weights of another shape and a missing axis', () => {
    for (const tau of [0, 1, -0.2, 1.5, Number.NaN]) expect(() => expectile([1, 2], tau)).toThrow(/tau/)
    expect(() => expectile([1, 2], 0.5, { weights: [1, -1] })).toThrow(/non-negative/)
    expect(() => expectile([1, 2], 0.5, { weights: [1, 1, 1] })).toThrow(/weights/)
    expect(() => expectile([1, 2], 0.5, { axis: 1 })).toThrow(/axis/)
  })
})

describe('expectile against other routes and its own invariants', () => {
  const sample = fc.array(fc.double({ min: -50, max: 50, noNaN: true, noDefaultInfinity: true }), {
    minLength: 1,
    maxLength: 25,
  })
  const level = fc.double({ min: 0.02, max: 0.98, noNaN: true })

  it('agrees with iteratively reweighted means, weighted or not', () => {
    fc.assert(
      fc.property(sample, level, fc.integer({ min: 1, max: 4 }), (xs, tau, scale) => {
        const ws = xs.map((_, i) => 1 + ((i * scale) % 4))
        const exact = expectile(xs, tau, { weights: ws })
        return Math.abs(exact - reweighted(xs, ws, tau)) < 1e-8 * (1 + Math.abs(exact))
      }),
    )
  })

  it('satisfies the balance condition', () => {
    fc.assert(
      fc.property(sample, level, (xs, tau) => {
        const ws = xs.map(() => 1)
        const m = expectile(xs, tau)
        const scale = xs.reduce((a, x) => a + Math.abs(x - m), 0) + 1
        return Math.abs(balance(xs, ws, tau, m)) < 1e-9 * scale
      }),
    )
  })

  it('lies between the smallest and the largest value and does not depend on the order', () => {
    fc.assert(
      fc.property(sample, level, (xs, tau) => {
        const m = expectile(xs, tau)
        const shuffled = [...xs].reverse()
        return (
          m >= Math.min(...xs) - 1e-12 && m <= Math.max(...xs) + 1e-12 && Math.abs(expectile(shuffled, tau) - m) < 1e-10
        )
      }),
    )
  })

  it('is equivariant under a positive scale and a shift, and mirrors under a sign change at 1 - tau', () => {
    fc.assert(
      fc.property(
        sample,
        level,
        fc.double({ min: 0.1, max: 10, noNaN: true }),
        fc.double({ min: -20, max: 20, noNaN: true }),
        (xs, tau, a, b) => {
          const m = expectile(xs, tau)
          const moved = expectile(
            xs.map((x) => a * x + b),
            tau,
          )
          const mirrored = expectile(
            xs.map((x) => -x),
            1 - tau,
          )
          return (
            Math.abs(moved - (a * m + b)) < 1e-8 * (1 + a * Math.abs(m) + Math.abs(b)) &&
            Math.abs(mirrored + m) < 1e-8 * (1 + Math.abs(m))
          )
        },
      ),
    )
  })

  it('treats an integer weight as repeating the value', () => {
    fc.assert(
      fc.property(sample, level, (xs, tau) => {
        const counts = xs.map((_, i) => 1 + (i % 3))
        const repeated = xs.flatMap((x, i) => new Array<number>(counts[i] ?? 1).fill(x))
        return Math.abs(expectile(xs, tau, { weights: counts }) - expectile(repeated, tau)) < 1e-9
      }),
    )
  })

  it('along an axis equals the expectile of each slice', () => {
    fc.assert(
      fc.property(
        fc.array(fc.array(fc.double({ min: -9, max: 9, noNaN: true }), { minLength: 4, maxLength: 4 }), {
          minLength: 1,
          maxLength: 5,
        }),
        level,
        (rows, tau) => {
          const along = expectile(rows, tau, { axis: 1 })
          return rows.every((row, i) => Math.abs((along.data[i] ?? Number.NaN) - expectile(row, tau)) < 1e-12)
        },
      ),
    )
  })
})
