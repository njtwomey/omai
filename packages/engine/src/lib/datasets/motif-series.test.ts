import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { type MotifOccurrence, motifSeries } from './motif-series.ts'

const made = (seed: number, knobs: Record<string, number> = {}) =>
  generate(motifSeries, { key: key(seed), knobs: { n: 3000, motifs: 3, occurrences: 4, motifLength: 50, ...knobs } })

const occurrencesOf = (truth: { extra?: Readonly<Record<string, unknown>> }): MotifOccurrence[] =>
  (truth.extra ?? {})['occurrences'] as MotifOccurrence[]

/** The z-normalised Euclidean distance between two windows. */
const zDistance = (a: readonly number[], b: readonly number[]): number => {
  const norm = (v: readonly number[]): number[] => {
    const m = v.reduce((s, x) => s + x, 0) / v.length
    const sd = Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length)
    return v.map((x) => (x - m) / sd)
  }
  const [p, q] = [norm(a), norm(b)]
  return Math.sqrt(p.reduce((s, x, i) => s + (x - (q[i] as number)) ** 2, 0))
}

describe('motifSeries', () => {
  it('plants every copy of every motif once, apart from the others, and labels exactly those samples', () => {
    const { data, truth } = made(1)
    const placed = occurrencesOf(truth)
    expect(placed.length).toBe(12)
    for (let m = 0; m < 3; m++) expect(placed.filter((o) => o.motif === m).length).toBe(4)
    const starts = placed.map((o) => o.start).sort((a, b) => a - b)
    starts.forEach((s, i) => {
      expect(s).toBeGreaterThanOrEqual(0)
      expect(s + 50).toBeLessThanOrEqual(3000)
      if (i > 0) expect(s - (starts[i - 1] as number)).toBeGreaterThanOrEqual(50)
    })
    const marks = toFlat((truth.latents ?? {})['labels'] as Tensor)
    expect(marks.filter((v) => v > 0).length).toBe(12 * 50)
    for (const o of placed) for (let i = 0; i < 50; i++) expect(marks[o.start + i]).toBe(o.motif + 1)
    expect(data.values.shape).toEqual([3000, 1])
    expect(((truth.extra ?? {})['motifStarts'] as number[][]).map((s) => s.length)).toEqual([4, 4, 4])
  })

  it('has copies equal to the motif, scaled and shifted, when there is no noise', () => {
    const { data, truth } = made(2, { noise: 0, wander: 0 })
    const shapes = toArray((truth.extra ?? {})['motifs'] as Tensor) as number[][]
    const y = toFlat(data.values)
    for (const o of occurrencesOf(truth))
      (shapes[o.motif] as number[]).forEach((v, i) => {
        expect(y[o.start + i]).toBeCloseTo(o.offset + o.scale * v, 12)
      })
    const planted = toFlat((truth.latents ?? {})['planted'] as Tensor)
    planted.forEach((v, i) => {
      expect(y[i]).toBeCloseTo(v, 12)
    })
  })

  it('has copies of one motif close and copies of different motifs far apart after z-normalising', () => {
    const { data, truth } = made(3, { noise: 0.1, scaleJitter: 0.3, offsetJitter: 2 })
    const y = toFlat(data.values)
    const placed = occurrencesOf(truth)
    const window = (o: MotifOccurrence): number[] => y.slice(o.start, o.start + 50)
    const same: number[] = []
    const different: number[] = []
    placed.forEach((a, i) => {
      placed.slice(i + 1).forEach((b) => {
        ;(a.motif === b.motif ? same : different).push(zDistance(window(a), window(b)))
      })
    })
    const average = (v: number[]): number => v.reduce((s, x) => s + x, 0) / v.length
    expect(average(same)).toBeLessThan(0.3 * average(different))
    expect(Math.max(...same)).toBeLessThan(Math.min(...different))
  })

  it('has the noise asked for around the planted signal', () => {
    const { data, truth } = made(4, { n: 20000, occurrences: 2, noise: 0.4, wander: 0 })
    const planted = toFlat((truth.latents ?? {})['planted'] as Tensor)
    const r = toFlat(data.values).map((v, i) => v - (planted[i] as number))
    expect(Math.sqrt(r.reduce((s, v) => s + v * v, 0) / r.length)).toBeCloseTo(0.4, 1)
  })

  it('makes the series longer when the copies need the room', () => {
    const { data, truth } = made(5, { n: 300, motifs: 3, occurrences: 4 })
    expect(data.values.shape).toEqual([2 * 50 * 12, 1])
    expect(occurrencesOf(truth).length).toBe(12)
  })

  it('is the same for the same key', () => {
    expect(toFlat(made(6).data.values)).toEqual(toFlat(made(6).data.values))
  })
})
