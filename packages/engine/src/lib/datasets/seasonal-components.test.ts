import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { arange, type Tensor, toFlat } from '../tensor/index.ts'
import { seasonalSeries } from './timeseries.ts'

const made = (seed: number, knobs: Record<string, number | boolean> = {}) =>
  generate(seasonalSeries, { key: key(seed), knobs: { n: 120, period: 12, harmonics: 3, ...knobs } })

const part = (truth: { latents?: Readonly<Record<string, unknown>> }, name: string): number[] =>
  toFlat((truth.latents ?? {})[name] as Tensor)

const extra = (truth: { extra?: Readonly<Record<string, unknown>> }, name: string): number[] =>
  toFlat((truth.extra ?? {})[name] as Tensor)

/** The seasonal part from the truth's amplitudes and phases alone. */
const rebuilt = (truth: Parameters<typeof extra>[0], n: number, period: number): number[] => {
  const amplitudes = extra(truth, 'amplitudes')
  const phases = extra(truth, 'phases')
  return toFlat(arange(n)).map((t) =>
    amplitudes.reduce((s, a, j) => s + a * Math.cos((2 * Math.PI * (j + 1) * t) / period - (phases[j] as number)), 0),
  )
}

describe('seasonalSeries components', () => {
  it('starts the trend at the level and adds the slope each step', () => {
    const { truth } = made(1, { level: 25, trend: 0.5 })
    const trend = part(truth, 'trend')
    expect(trend[0]).toBe(25)
    expect(trend[10]).toBeCloseTo(30, 12)
    expect((truth.extra ?? {})['level']).toBe(25)
  })

  it('the seasonal part is the sum of the harmonics named by the truth, and its largest swing is the amplitude', () => {
    for (const phase of [0, 0.9, 5]) {
      const { truth } = made(2, { amplitude: 3, phase })
      const seasonal = part(truth, 'seasonal')
      rebuilt(truth, 120, 12).forEach((v, t) => {
        expect(v).toBeCloseTo(seasonal[t] as number, 9)
      })
      expect(Math.max(...seasonal.slice(0, 12).map(Math.abs))).toBeCloseTo(3, 9)
      expect(extra(truth, 'phases').every((p) => p >= 0 && p < 2 * Math.PI)).toBe(true)
      expect(extra(truth, 'amplitudes').length).toBe(3)
    }
  })

  it('a phase of a quarter turn of the fundamental moves the pattern three steps of twelve', () => {
    const base = part(made(3).truth, 'seasonal')
    const moved = part(made(3, { phase: Math.PI / 2 }).truth, 'seasonal')
    base.slice(3, 100).forEach((v, t) => {
      expect(moved[t]).toBeCloseTo(v, 9)
    })
  })

  it('the multiplicative swing is the additive one times the trend over ten', () => {
    const additive = part(made(4).truth, 'seasonal')
    const { truth } = made(4, { multiplicative: true, level: 40 })
    const trend = part(truth, 'trend')
    part(truth, 'seasonal').forEach((v, t) => {
      expect(v).toBeCloseTo(((additive[t] as number) * (trend[t] as number)) / 10, 9)
    })
    expect(extra(truth, 'amplitudes').length).toBe(3)
  })

  it('the remainder is AR(1) with the asked coefficient and marginal deviation', () => {
    const { truth } = made(5, { n: 40000, phi: 0.7, noise: 2 })
    const r = part(truth, 'remainder')
    const sd = Math.sqrt(r.reduce((s, v) => s + v * v, 0) / r.length)
    const lag = r.slice(1).reduce((s, v, i) => s + v * (r[i] as number), 0) / r.reduce((s, v) => s + v * v, 0)
    expect(lag).toBeCloseTo(0.7, 1)
    expect(sd).toBeCloseTo(2, 1)
  })
})
