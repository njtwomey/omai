import { describe, expect, it } from 'vitest'
import { generate, timeSeries } from '../data/index.ts'
import { key } from '../random/index.ts'
import { arange, toFlat } from '../tensor/index.ts'
import { delayedPair, withGaps } from './series-gaps.ts'
import { subsampleSeries } from './timeseries.ts'

const ramp = (n: number): ReturnType<typeof timeSeries> => timeSeries(arange(n))

const latent = (truth: { latents?: Readonly<Record<string, unknown>> }, name: string): number[] =>
  toFlat((truth.latents ?? {})[name] as never)

describe('withGaps', () => {
  it('keeps the values and times of the steps that stay, and the truth names the rest', () => {
    const s = ramp(500)
    const { data, truth } = withGaps(s, { fraction: 0.3, meanGap: 6, key: key(1) })
    const kept = latent(truth, 'kept')
    expect(toFlat(data.values)).toEqual(kept)
    expect(toFlat(data.times)).toEqual(kept)
    expect(kept.length).toBeLessThan(500)
    const gaps = latent(truth, 'gaps')
    const mask = latent(truth, 'missing')
    let removed = 0
    for (let g = 0; g < gaps.length; g += 2) {
      const [start, length] = [gaps[g] as number, gaps[g + 1] as number]
      removed += length
      for (let i = start; i < start + length; i++) expect(mask[i]).toBe(1)
      expect(mask[start + length] ?? 0).toBe(0)
    }
    expect(removed).toBe(500 - kept.length)
    expect(toFlat((truth.latents ?? {})['complete'] as never)).toEqual(toFlat(s.values))
  })

  it('removes the requested fraction in stretches of the requested mean length', () => {
    const { truth } = withGaps(ramp(100_000), { fraction: 0.2, meanGap: 12, key: key(2) })
    const extra = truth.extra as { fraction: number; meanGap: number }
    expect(extra.fraction).toBeGreaterThan(0.19)
    expect(extra.fraction).toBeLessThan(0.21)
    expect(extra.meanGap).toBeGreaterThan(11.4)
    expect(extra.meanGap).toBeLessThan(12.6)
  })

  it('makes far fewer, longer gaps than removing the same fraction of steps at random', () => {
    const n = 20_000
    const { truth } = withGaps(ramp(n), { fraction: 0.2, meanGap: 10, key: key(3) })
    const stretches = latent(truth, 'gaps').length / 2
    const thinned = toFlat(subsampleSeries(ramp(n), key(3), 0.8).times)
    let runs = 0
    for (let i = 1; i < thinned.length; i++) if ((thinned[i] as number) - (thinned[i - 1] as number) > 1) runs++
    expect(stretches).toBeLessThan(0.3 * runs)
  })

  it('can keep every time and mark the removed values NaN, and removes nothing at fraction 0', () => {
    const s = ramp(300)
    const { data, truth } = withGaps(s, { fraction: 0.25, meanGap: 5, as: 'nan', key: key(4) })
    const values = toFlat(data.values)
    const mask = latent(truth, 'missing')
    expect(values).toHaveLength(300)
    for (const [i, v] of values.entries()) expect(Number.isNaN(v)).toBe(mask[i] === 1)
    expect(toFlat(data.times)).toEqual(toFlat(s.times))
    expect(withGaps(s, { fraction: 0, key: key(4) }).data.values.shape).toEqual([300, 1])
  })

  it('is the same for the same key, and refuses a fraction of 1 or a mean gap below 1', () => {
    const a = latent(withGaps(ramp(400), { key: key(5) }).truth, 'gaps')
    expect(latent(withGaps(ramp(400), { key: key(5) }).truth, 'gaps')).toEqual(a)
    expect(latent(withGaps(ramp(400), { key: key(6) }).truth, 'gaps')).not.toEqual(a)
    expect(() => withGaps(ramp(10), { fraction: 1, key: key(0) })).toThrow()
    expect(() => withGaps(ramp(10), { meanGap: 0.5, key: key(0) })).toThrow()
  })
})

describe('delayedPair', () => {
  const columns = (data: { values: never }): [number[], number[]] => {
    const flat = toFlat(data.values)
    return [flat.filter((_, i) => i % 2 === 0), flat.filter((_, i) => i % 2 === 1)]
  }
  const crossCorrelation = (x: readonly number[], y: readonly number[], h: number): number => {
    const n = x.length
    const mx = x.reduce((t, v) => t + v, 0) / n
    const my = y.reduce((t, v) => t + v, 0) / n
    let xy = 0
    let xx = 0
    let yy = 0
    for (let t = 0; t < n; t++) {
      xx += ((x[t] as number) - mx) ** 2
      yy += ((y[t] as number) - my) ** 2
      if (t + h >= 0 && t + h < n) xy += ((x[t] as number) - mx) * ((y[t + h] as number) - my)
    }
    return xy / Math.sqrt(xx * yy)
  }

  it('is the first series delayed by the lag and scaled when there is no noise', () => {
    const { data } = generate(delayedPair, { knobs: { n: 300, lag: 7, gain: -2, noise: 0 }, key: key(1) })
    const [x, y] = columns(data as never)
    for (let t = 7; t < 300; t++) expect(y[t]).toBeCloseTo(-2 * (x[t - 7] as number), 12)
  })

  it('has its largest cross-correlation at the lag, as the truth says', () => {
    for (const lag of [0, 3, 12]) {
      const { data, truth } = generate(delayedPair, { knobs: { n: 20_000, lag, noise: 0.5 }, key: key(lag + 1) })
      const [x, y] = columns(data as never)
      const f = (truth.extra as { crossCorrelation: (h: number) => number }).crossCorrelation
      const hs = Array.from({ length: 41 }, (_, i) => i - 20)
      const empirical = hs.map((h) => crossCorrelation(x, y, h))
      expect(hs[empirical.indexOf(Math.max(...empirical))], String(lag)).toBe(lag)
      for (const h of [lag - 2, lag, lag + 3]) expect(crossCorrelation(x, y, h)).toBeCloseTo(f(h), 1)
    }
  })

  it('turns the correlation negative with a negative gain', () => {
    const { data, truth } = generate(delayedPair, { knobs: { n: 20_000, lag: 4, gain: -1 }, key: key(9) })
    const [x, y] = columns(data as never)
    const f = (truth.extra as { crossCorrelation: (h: number) => number }).crossCorrelation
    expect(f(4)).toBeLessThan(-0.85)
    expect(crossCorrelation(x, y, 4)).toBeLessThan(-0.8)
  })
})
