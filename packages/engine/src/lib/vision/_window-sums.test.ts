import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../testing/arbitrary.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { windowSums, windowSumsBound } from './_window-sums.ts'

/** Non-negative terms from a key: `scale` times a uniform number, rounded to steps of `step` when `step` is given. */
function termsOf(seed: number, n: number, scale: number, step?: number): Float64Array {
  const u = toFlat(uniform(key(seed), [n]))
  return Float64Array.from(u, (v) => (step === undefined ? v * scale : Math.round((v * scale) / step) * step))
}

/** The sums of each window's terms added in the window's order, row by row (the sums the running sums replace). */
function direct(terms: Float64Array, rows: number, cols: number, win: number): Float64Array {
  const ow = cols - win + 1
  const out = new Float64Array((rows - win + 1) * ow)
  for (let y = 0; y <= rows - win; y++)
    for (let x = 0; x < ow; x++) {
      let s = 0
      for (let dy = 0; dy < win; dy++) for (let dx = 0; dx < win; dx++) s += terms[(y + dy) * cols + x + dx] ?? 0
      out[y * ow + x] = s
    }
  return out
}

/** The running sums into a fresh array. */
function running(terms: Float64Array, rows: number, cols: number, win: number): Float64Array {
  const ow = cols - win + 1
  const out = new Float64Array((rows - win + 1) * ow)
  windowSums(terms, rows, cols, win, new Float64Array((rows + 1) * ow), out)
  return out
}

/** The largest distance between two arrays. */
function farthest(a: Float64Array, b: Float64Array): number {
  let d = 0
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs((a[i] ?? 0) - (b[i] ?? 0)))
  return d
}

describe('window sums by running sums', () => {
  it('are the sums of the terms to the bit when the terms are exact in binary', () => {
    for (const [rows, cols, win] of [
      [9, 13, 3],
      [6, 6, 6],
      [20, 7, 1],
      [15, 15, 5],
      [12, 40, 9],
    ] as const) {
      // Multiples of 1/64 up to 1: every partial sum is exact, in either order.
      const t = termsOf(rows * cols, rows * cols, 1, 1 / 64)
      const a = running(t, rows, cols, win)
      const b = direct(t, rows, cols, win)
      for (let i = 0; i < a.length; i++)
        expect(Object.is(a[i], b[i]), `${rows}x${cols} window ${win} at ${i}`).toBe(true)
    }
  })

  it('stay within the bound of the direct sums, whatever the terms', () => {
    const cases: [string, Float64Array][] = []
    const n = 40 * 60
    cases.push(['uniform', termsOf(1, n, 1)])
    cases.push(['large', termsOf(2, n, 1e6)])
    const spikes = termsOf(3, n, 1)
    for (let i = 0; i < n; i += 97) spikes[i] = 1e9
    cases.push(['spikes', spikes])
    const wide = termsOf(4, n, 1)
    for (let i = 0; i < n; i++) wide[i] = (wide[i] ?? 0) * 10 ** (-8 + (16 * ((i * 7919) % 13)) / 12)
    cases.push(['wide range', wide])
    for (const [name, t] of cases)
      for (const win of [2, 3, 5, 9, 15]) {
        const largest = t.reduce((m, v) => Math.max(m, v), 0)
        const bound = windowSumsBound(40, 60, win, largest)
        const gap = farthest(running(t, 40, 60, win), direct(t, 40, 60, win))
        expect(gap, `${name}, window ${win}`).toBeLessThanOrEqual(bound)
        // The bound is a worst case; the sums are within a few ulps of the largest sum.
        expect(gap, `${name}, window ${win}`).toBeLessThan(1e-9 * largest * win * win)
      }
  })

  it('hold for random shapes, windows and terms', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 9 }),
        fc.integer({ min: 0, max: 14 }),
        fc.integer({ min: 0, max: 14 }),
        fc.integer({ min: 0, max: 1000 }),
        fc.double({ min: 1e-6, max: 1e6, noNaN: true }),
        (win, extraRows, extraCols, seed, scale) => {
          const rows = win + extraRows
          const cols = win + extraCols
          const t = termsOf(seed, rows * cols, scale)
          const largest = t.reduce((m, v) => Math.max(m, v), 0)
          expect(farthest(running(t, rows, cols, win), direct(t, rows, cols, win))).toBeLessThanOrEqual(
            windowSumsBound(rows, cols, win, largest),
          )
        },
      ),
      { numRuns: RUNS },
    )
  })

  it('write each sum where the strides say', () => {
    const rows = 7
    const cols = 9
    const win = 3
    const t = termsOf(5, rows * cols, 1)
    const plain = running(t, rows, cols, win)
    const ow = cols - win + 1
    const oh = rows - win + 1
    // A volume of 4 slices (the sums of one slice interleaved with three others) with a margin of 2 columns at the start.
    const out = new Float64Array(oh * (ow + 2) * 4).fill(-1)
    windowSums(t, rows, cols, win, new Float64Array((rows + 1) * ow), out, 2 * 4 + 1, (ow + 2) * 4, 4)
    for (let y = 0; y < oh; y++)
      for (let x = 0; x < ow; x++) expect(out[(y * (ow + 2) + 2 + x) * 4 + 1]).toBe(plain[y * ow + x])
    // The other slices and the margin are untouched.
    expect(out.filter((v) => v !== -1).length).toBe(oh * ow)
  })

  it('have a bound of zero for one-term windows, and a bound that grows with each of its arguments', () => {
    expect(windowSumsBound(10, 10, 1, 5)).toBe(0)
    const b = windowSumsBound(100, 100, 5, 1)
    expect(windowSumsBound(200, 100, 5, 1)).toBeGreaterThan(b)
    expect(windowSumsBound(100, 200, 5, 1)).toBeGreaterThan(b)
    expect(windowSumsBound(100, 100, 7, 1)).toBeGreaterThan(b)
    expect(windowSumsBound(100, 100, 5, 2)).toBeCloseTo(2 * b, 20)
    // A megapixel image and a window of 5: about 2e-11 of the largest term.
    expect(windowSumsBound(1000, 1000, 5, 1)).toBeGreaterThan(1e-11)
    expect(windowSumsBound(1000, 1000, 5, 1)).toBeLessThan(5e-11)
  })
})
