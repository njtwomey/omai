import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { changepointSeries } from './changepoints.ts'

type Segment = { start: number; end: number; parameters: Record<string, number> }

const segmentsOf = (seed: number, knobs: Record<string, number | string>): Segment[] =>
  (generate(changepointSeries, { key: key(seed), knobs: { n: 4000, hazard: 0.02, ...knobs } }).truth.extra ?? {})[
    'segments'
  ] as Segment[]

const steps = (segments: Segment[], name: string): number[] =>
  segments
    .slice(1)
    .map((s, i) => (s.parameters[name] as number) - ((segments[i] as Segment).parameters[name] as number))

describe('changepointSeries jumps and gaps', () => {
  it('keeps the means minJump noises apart when asked, which the prior alone does not', () => {
    let closeAtDefault = 0
    for (let seed = 0; seed < 5; seed++) {
      const kept = steps(segmentsOf(seed, { kind: 'mean', noise: 2, minJump: 1.5 }), 'mean')
      expect(kept.length).toBeGreaterThan(30)
      for (const d of kept) expect(Math.abs(d)).toBeGreaterThanOrEqual(3 - 1e-9)
      closeAtDefault += steps(segmentsOf(seed, { kind: 'mean', noise: 2 }), 'mean').filter(
        (d) => Math.abs(d) < 3,
      ).length
    }
    expect(closeAtDefault).toBeGreaterThan(5)
  })

  it('keeps variances and rates a factor minRatio apart', () => {
    for (const [kind, name] of [
      ['variance', 'variance'],
      ['rate', 'rate'],
    ] as const)
      for (let seed = 0; seed < 4; seed++) {
        const segments = segmentsOf(seed, { kind, minRatio: 3 })
        segments.slice(1).forEach((s, i) => {
          const ratio = (s.parameters[name] as number) / ((segments[i] as Segment).parameters[name] as number)
          expect(ratio >= 3 - 1e-9 || ratio <= 1 / 3 + 1e-9).toBe(true)
        })
      }
  })

  it('keeps AR coefficients and trend slopes minJump apart', () => {
    for (let seed = 0; seed < 4; seed++) {
      for (const d of steps(segmentsOf(seed, { kind: 'ar', minJump: 0.4 }), 'phi'))
        expect(Math.abs(d)).toBeGreaterThanOrEqual(0.4 - 1e-9)
      for (const d of steps(segmentsOf(seed, { kind: 'trend', minJump: 2, slope: 0.1 }), 'slope'))
        expect(Math.abs(d)).toBeGreaterThanOrEqual(0.2 - 1e-9)
    }
  })

  it('has segments about meanGap long in place of the hazard, with the shortest segment counted', () => {
    const { truth } = generate(changepointSeries, { key: key(1), knobs: { n: 100000, meanGap: 40, hazard: 0.5 } })
    const count = (truth.changepoints ?? []).length + 1
    expect(100000 / count).toBeGreaterThan(36)
    expect(100000 / count).toBeLessThan(44)
    expect((truth.extra ?? {})['hazard']).toBeCloseTo(1 / 40, 12)
    const longer = generate(changepointSeries, { key: key(2), knobs: { n: 100000, meanGap: 60, minSegment: 20 } })
    const lengths = ((longer.truth.extra ?? {})['segments'] as Segment[]).map((s) => s.end - s.start)
    expect(Math.min(...lengths.slice(0, -1))).toBeGreaterThanOrEqual(20)
    expect(lengths.reduce((a, b) => a + b, 0) / lengths.length).toBeGreaterThan(54)
    expect(lengths.reduce((a, b) => a + b, 0) / lengths.length).toBeLessThan(66)
  })

  it('refuses a mean gap that cannot fit the shortest segment', () => {
    expect(() => generate(changepointSeries, { key: key(0), knobs: { meanGap: 5, minSegment: 5 } })).toThrow(
      /must exceed/,
    )
  })

  it('is unchanged at the defaults, by the same key', () => {
    const a = generate(changepointSeries, { key: key(3), knobs: { n: 200 } })
    const b = generate(changepointSeries, { key: key(3), knobs: { n: 200, meanGap: 0, minJump: 0, minRatio: 1 } })
    expect(toFlat(a.data.values)).toEqual(toFlat(b.data.values))
  })
})
