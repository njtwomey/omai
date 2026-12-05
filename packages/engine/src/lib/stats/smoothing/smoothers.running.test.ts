// The running median with a sorted window kept between positions against the median of every window taken afresh (what it replaced):
// the same bits for every series, window and alignment, including ties, infinities (whose neighbours give NaN in the
// interpolation of `median`), values whose difference overflows, NaN and negative zero.
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { median } from '../quantiles.ts'
import { runningMedian, runningStatistic } from './smoothers.ts'

function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

const series: readonly (readonly [string, (u: () => number, i: number) => number])[] = [
  ['uniform', (u) => u()],
  ['ties', (u) => Math.floor(u() * 4)],
  ['monotone', (_u, i) => i * i],
  ['descending', (_u, i) => 100 - i],
  ['constant', () => 2.5],
  ['infinities', (u, i) => (i % 7 === 3 ? Number.POSITIVE_INFINITY : i % 11 === 5 ? Number.NEGATIVE_INFINITY : u())],
  ['overflowing differences', (u, i) => (i % 3 === 0 ? 1.7e308 : i % 3 === 1 ? -1.7e308 : u())],
  ['NaN', (u, i) => (i === 11 || i === 12 ? Number.NaN : u())],
  ['negative zero', (u, i) => (i % 5 === 0 ? -0 : i % 5 === 1 ? 0 : u() - 0.5)],
]

function sameBits(got: readonly number[], want: readonly number[]): boolean {
  return got.length === want.length && got.every((v, i) => Object.is(v, want[i]))
}

describe('runningMedian', () => {
  it('equals the median of every window taken afresh, bit for bit, for every window length and alignment', () => {
    const windows = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 30, 51, 200]
    for (const [name, draw] of series) {
      const u = lcg(40 + name.length)
      const x = Array.from({ length: 120 }, (_, i) => draw(u, i))
      for (const window of windows) {
        for (const center of [true, false]) {
          const got = toFlat(runningMedian(x, window, { center }))
          const want = toFlat(runningStatistic(x, window, (w) => median(w), { center }))
          expect(sameBits(got, want), `${name}, window ${window}, center ${center}`).toBe(true)
        }
      }
    }
  })

  it('handles series shorter than the window, a single value and the examples', () => {
    expect(toFlat(runningMedian([3.5], 1))).toEqual([3.5])
    expect(toFlat(runningMedian([3.5, -1], 5)).every(Number.isNaN)).toBe(true)
    expect(toFlat(runningMedian([1, 9, 2, 3, 8], 3))).toEqual([Number.NaN, 2, 3, 3, Number.NaN])
    expect(toFlat(runningMedian([1, 9, 2, 3, 8], 2, { center: false }))).toEqual([Number.NaN, 5, 5.5, 2.5, 5.5])
  })

  it('rejects a window that is not a positive integer and an empty series, with the same messages as runningStatistic', () => {
    for (const bad of [0, -2, 2.5]) {
      expect(() => runningMedian([1, 2, 3], bad)).toThrow('running: the window must be a positive integer')
    }
    expect(() => runningMedian([], 3)).toThrow(OmaiError)
    expect(() => runningMedian([], 3)).toThrow('runningStatistic: needs at least 1 observations')
  })
})
