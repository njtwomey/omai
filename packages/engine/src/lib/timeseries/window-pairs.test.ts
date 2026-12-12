import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { arange, stack, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { windowPairs } from './window-pairs.ts'

const ints = (t: Tensor): number[] => Array.from(toFlat(t))

describe('windowPairs', () => {
  const series = arange(100)

  it('cuts the anchor and positive windows from the starts it reports, the positive within the neighbourhood', () => {
    const pairs = windowPairs(series, { window: 5, batch: 50, neighbourhood: 7 }, key(0))
    const starts = ints(pairs.starts)
    const offsets = ints(pairs.offsets)
    const anchors = toArray(pairs.anchors) as number[][]
    const positives = toArray(pairs.positives) as number[][]
    expect(pairs.anchors.shape).toEqual([50, 5])
    for (const [i, start] of starts.entries()) {
      // The series is 0, 1, 2, ..., so a window is its start and the next four steps.
      expect(anchors[i]).toEqual([0, 1, 2, 3, 4].map((v) => v + start))
      expect(positives[i]).toEqual([0, 1, 2, 3, 4].map((v) => v + start + (offsets[i] as number)))
      expect(Math.abs(offsets[i] as number)).toBeLessThanOrEqual(7)
      expect(start).toBeGreaterThanOrEqual(0)
      expect(start + (offsets[i] as number)).toBeGreaterThanOrEqual(0)
      expect(start + (offsets[i] as number)).toBeLessThanOrEqual(95)
    }
    // Both signs and zero occur over 50 draws from [-7, 7].
    expect(offsets.some((o) => o < 0)).toBe(true)
    expect(offsets.some((o) => o > 0)).toBe(true)
  })

  it('makes the positive the anchor with no neighbourhood, and keeps windows inside the series at its ends', () => {
    const same = windowPairs(series, { window: 5, batch: 10, neighbourhood: 0 }, key(1))
    expect(ints(same.offsets)).toEqual(Array.from(ints(same.starts), () => 0))
    expect(toArray(same.positives)).toEqual(toArray(same.anchors))
    // A window as long as the series can only start at 0.
    const whole = windowPairs(series, { window: 100, batch: 3, neighbourhood: 50 }, key(2))
    expect(ints(whole.starts)).toEqual([0, 0, 0])
    expect(ints(whole.offsets)).toEqual([0, 0, 0])
  })

  it('takes windows of a multivariate series and is repeatable for a key', () => {
    const multi = stack([arange(60), normal(key(3), [60])], 1)
    const a = windowPairs(multi, { window: 6, batch: 4, neighbourhood: 3 }, key(4))
    expect(a.anchors.shape).toEqual([4, 6, 2])
    const b = windowPairs(multi, { window: 6, batch: 4, neighbourhood: 3 }, key(4))
    expect(toArray(b.anchors)).toEqual(toArray(a.anchors))
    expect(ints(b.starts)).toEqual(ints(a.starts))
    const starts = ints(a.starts)
    const first = (toArray(a.anchors) as number[][][]).map((w) => w[0]?.[0])
    expect(first).toEqual(starts)
  })

  it('draws far negatives at least minDistance from each anchor, uniformly over the allowed starts', () => {
    const pairs = windowPairs(
      series,
      { window: 5, batch: 200, neighbourhood: 3, negatives: 'far', minDistance: 30 },
      key(5),
    )
    const starts = ints(pairs.starts)
    const far = ints(pairs.negativeStarts as Tensor)
    for (const [i, s] of starts.entries()) {
      expect(Math.abs((far[i] as number) - s)).toBeGreaterThanOrEqual(30)
      expect(far[i] as number).toBeGreaterThanOrEqual(0)
      expect(far[i] as number).toBeLessThanOrEqual(95)
    }
    const negatives = toArray(pairs.negatives as Tensor) as number[][]
    expect(negatives[0]?.[0]).toBe(far[0])
    // Both sides of the anchor are used.
    expect(starts.some((s, i) => (far[i] as number) < s)).toBe(true)
    expect(starts.some((s, i) => (far[i] as number) > s)).toBe(true)
    expect(windowPairs(series, { window: 5, batch: 2, neighbourhood: 0 }, key(6)).negatives).toBeUndefined()
  })

  it('refuses a window longer than the series, bad sizes, and far negatives with no room', () => {
    expect(() => windowPairs(series, { window: 101, batch: 1, neighbourhood: 1 }, key(0))).toThrow(/does not fit/)
    expect(() => windowPairs(series, { window: 0, batch: 1, neighbourhood: 1 }, key(0))).toThrow(/positive/)
    expect(() => windowPairs(series, { window: 5, batch: 1, neighbourhood: -1 }, key(0))).toThrow(/neighbourhood/)
    expect(() =>
      windowPairs(series, { window: 5, batch: 4, neighbourhood: 1, negatives: 'far', minDistance: 99 }, key(0)),
    ).toThrow(/no window/)
  })
})
