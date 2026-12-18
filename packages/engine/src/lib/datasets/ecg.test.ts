import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key, uniform } from '../random/index.ts'
import { findPeaks } from '../signal/index.ts'
import { argmax, item, toFlat } from '../tensor/index.ts'
import { syntheticBeat, syntheticEcg } from './ecg.ts'

const make = (knobs: Record<string, number | string>, seed = 7): ReturnType<typeof generate<never>> =>
  generate(syntheticEcg as never, { knobs, key: key(seed) })

const latent = (g: { truth: { latents?: Readonly<Record<string, unknown>> } }, name: string): number[] =>
  toFlat((g.truth.latents ?? {})[name] as never)

const correlation = (a: readonly number[], b: readonly number[]): number => {
  const ma = a.reduce((t, v) => t + v, 0) / a.length
  const mb = b.reduce((t, v) => t + v, 0) / b.length
  let ab = 0
  let aa = 0
  let bb = 0
  for (const [i, v] of a.entries()) {
    ab += (v - ma) * ((b[i] ?? 0) - mb)
    aa += (v - ma) ** 2
    bb += ((b[i] ?? 0) - mb) ** 2
  }
  return ab / Math.sqrt(aa * bb)
}

describe('syntheticEcg', () => {
  it('has the length of the record, one annotation per R peak, and the times of the peaks', () => {
    const g = make({ duration: 20, rate: 200 })
    const data = g.data as never as {
      values: { shape: number[] }
      events: { time: number; label: string }[]
      samplingRate: number
    }
    expect(data.values.shape).toEqual([4000, 1])
    expect(data.samplingRate).toBe(200)
    const peaks = latent(g, 'rPeaks')
    expect(data.events).toHaveLength(peaks.length)
    expect(data.events.every((e) => e.label === 'N')).toBe(true)
    for (const [i, e] of data.events.entries()) expect(Math.round(e.time * 200)).toBe(peaks[i])
  })

  it('puts each R peak at the top of the clean beat', () => {
    const g = make({ duration: 30, ectopicRate: 0.2 })
    const clean = latent(g, 'clean')
    const peaks = latent(g, 'rPeaks')
    expect(peaks.length).toBeGreaterThan(25)
    for (const p of peaks) {
      const window = clean.slice(p - 12, p + 13)
      const top = p - 12 + window.indexOf(Math.max(...window))
      expect(Math.abs(top - p)).toBeLessThanOrEqual(1)
    }
  })

  it('has the heart rate asked for, and more spread in the intervals with more breathing variability', () => {
    const calm = make({ duration: 120, heartRate: 80, variability: 0 })
    const breathing = make({ duration: 120, heartRate: 80, variability: 0.2 })
    const stat = (g: ReturnType<typeof make>): { mean: number; cv: number } => {
      const rr = latent(g, 'beatIntervals')
      const mean = rr.reduce((t, v) => t + v, 0) / rr.length
      const sd = Math.sqrt(rr.reduce((t, v) => t + (v - mean) ** 2, 0) / (rr.length - 1))
      return { mean, cv: sd / mean }
    }
    expect(stat(calm).mean).toBeCloseTo(0.75, 1)
    expect(stat(calm).cv).toBeLessThan(0.03)
    expect(stat(breathing).mean).toBeCloseTo(0.75, 1)
    expect(stat(breathing).cv).toBeGreaterThan(0.08)
  })

  it('has peaks that a height-and-distance detector finds, where random positions do not', () => {
    const g = make({ duration: 60, ectopicRate: 0.15 })
    const y = toFlat((g.data as never as { values: never }).values)
    const truth = latent(g, 'rPeaks')
    const found = findPeaks(y, { height: 0.6, distance: 0.25 * 250 }).peaks
    const hits = (guess: readonly number[], of: readonly number[]): number =>
      guess.filter((p) => of.some((q) => Math.abs(p - q) <= 12)).length
    const precision = hits(found, truth) / found.length
    const recall = hits(truth, found) / truth.length
    expect(precision).toBeGreaterThan(0.98)
    expect(recall).toBeGreaterThan(0.98)
    const random = Array.from(uniform(key(1), [truth.length], { low: 0, high: y.length }).data, Math.floor)
    expect(hits(random, truth) / random.length).toBeLessThan(0.3)
  })

  it('has ectopic beats that are early, followed by a pause, never in pairs, and taller', () => {
    const g = make({ duration: 200, heartRate: 60, variability: 0, ectopicRate: 0.3 })
    const flags = latent(g, 'ectopic')
    const rr = latent(g, 'beatIntervals')
    const clean = latent(g, 'clean')
    const peaks = latent(g, 'rPeaks')
    const share = flags.reduce((t, v) => t + v, 0) / flags.length
    expect(share).toBeGreaterThan(0.12)
    expect(share).toBeLessThan(0.3)
    for (const [i, f] of flags.entries()) {
      if (f === 0) {
        expect(clean[peaks[i] as number] as number).toBeGreaterThan(0.9)
        continue
      }
      expect(flags[i - 1]).toBe(0)
      expect(rr[i - 1] as number).toBeLessThan(0.8)
      if (i < rr.length) expect(rr[i] as number).toBeGreaterThan(1.2)
      expect(clean[peaks[i] as number] as number).toBeGreaterThan(1.3)
    }
    const data = g.data as never as { events: { label: string }[] }
    expect(data.events.filter((e) => e.label === 'V')).toHaveLength(flags.reduce((t, v) => t + v, 0))
  })

  it('has the fixed ectopic rhythms: bigeminy alternates and trigeminy puts one in three, with the pauses after', () => {
    for (const [pattern, every] of [
      ['bigeminy', 2],
      ['trigeminy', 3],
    ] as const) {
      const g = make({ duration: 60, rate: 100, ectopicPattern: pattern })
      const flags = latent(g, 'ectopic')
      flags.forEach((f, i) => {
        expect(f).toBe(i % every === every - 1 ? 1 : 0)
      })
      expect(flags.length).toBeGreaterThan(40)
      const labels = (g.data as { events: { label: string }[] }).events.map((e) => e.label)
      expect(labels.filter((l) => l === 'V').length).toBe(flags.filter((f) => f === 1).length)
      // An early beat comes at 0.7 of the interval and the next one after it at 1.3.
      const rr = latent(g, 'beatIntervals')
      const early = rr.filter((_, i) => flags[i + 1] === 1)
      const pause = rr.filter((_, i) => flags[i] === 1)
      expect(early.reduce((s, v) => s + v, 0) / early.length).toBeLessThan(0.8 * (60 / 70))
      expect(pause.reduce((s, v) => s + v, 0) / pause.length).toBeGreaterThan(1.2 * (60 / 70))
    }
  })

  it('is the clean signal when noise and drift are off, and the same for the same key', () => {
    const quiet = make({ duration: 10, noise: 0, wander: 0 })
    expect(toFlat((quiet.data as never as { values: never }).values)).toEqual(latent(quiet, 'clean'))
    const again = make({ duration: 10, noise: 0, wander: 0 })
    expect(latent(again, 'rPeaks')).toEqual(latent(quiet, 'rPeaks'))
    const other = make({ duration: 10, noise: 0, wander: 0 }, 8)
    expect(latent(other, 'rPeaks')).not.toEqual(latent(quiet, 'rPeaks'))
  })
})

describe('syntheticBeat', () => {
  it('has its R peak, of height about 1, at 0.3 s, over 0.8 s', () => {
    for (const rate of [100, 250, 360]) {
      const beat = syntheticBeat(rate)
      expect(beat.shape).toEqual([Math.round(0.8 * rate)])
      expect(item(argmax(beat))).toBe(Math.round(0.3 * rate))
      expect(Math.max(...toFlat(beat))).toBeCloseTo(1, 2)
    }
  })

  it('is the beat the generator repeats', () => {
    const g = make({ duration: 20, noise: 0, wander: 0 })
    const clean = latent(g, 'clean')
    const peaks = latent(g, 'rPeaks')
    const beat = toFlat(syntheticBeat(250))
    for (const p of peaks.slice(1, 6)) {
      expect(correlation(clean.slice(p - 20, p + 21), beat.slice(75 - 20, 75 + 21))).toBeGreaterThan(0.99)
    }
  })
})
