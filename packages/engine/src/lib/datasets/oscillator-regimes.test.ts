import { describe, expect, it } from 'vitest'
import { generate, type TruthRecord } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { oscillatorRegimes } from './index.ts'

const flat = (t: Tensor): number[] => Array.from(toFlat(t))

describe('oscillatorRegimes', () => {
  const knobs = {
    length: 3000,
    regimes: 3,
    shortestPeriod: 8,
    periodRatio: 1.6,
    meanDuration: 50,
    amplitude: 1.5,
    noise: 0,
  }
  const { data, truth } = generate(oscillatorRegimes, { key: key(1), knobs })
  const x = flat(data.x)
  const y = flat(data.y)
  const extra: TruthRecord = truth.extra ?? {}
  const starts = extra['segmentStarts'] as number[]
  const lengths = extra['segmentLengths'] as number[]
  const regimes = extra['segmentRegimes'] as number[]
  const periods = extra['periods'] as number[]
  const phases = flat((truth.latents ?? {})['phase'] as Tensor)

  it('has the shape of the series, the regime of every step, and periods that grow geometrically', () => {
    expect(data.x.shape).toEqual([3000, 1])
    expect(data.y.shape).toEqual([3000])
    expect(periods.map((p) => Math.round(p * 1e9) / 1e9)).toEqual([8, 12.8, 20.48])
    expect(new Set(y)).toEqual(new Set([0, 1, 2]))
    expect(data.classes).toEqual(['regime 0', 'regime 1', 'regime 2'])
  })

  it('writes each segment as the sine of its regime from its own phase, with no noise: x = A sin(2 pi s / P + phase)', () => {
    for (const [j, start] of starts.entries()) {
      for (let s = 0; s < Math.min(lengths[j] as number, 3000 - start); s++) {
        const t = start + s
        expect(y[t]).toBe(regimes[j])
        expect(x[t] as number).toBeCloseTo(
          1.5 * Math.sin((2 * Math.PI * s) / (periods[regimes[j] as number] as number) + (phases[t] as number)),
          12,
        )
      }
    }
  })

  it('switches to a different regime each time, after geometric durations of the stated mean', () => {
    for (let j = 1; j < regimes.length; j++) expect(regimes[j]).not.toBe(regimes[j - 1])
    // Segments tile the series without gaps.
    starts.forEach((s, j) => {
      expect(s).toBe(j === 0 ? 0 : (starts[j - 1] as number) + (lengths[j - 1] as number))
    })
    const long = generate(oscillatorRegimes, { key: key(2), knobs: { ...knobs, length: 30000 } }).truth.extra?.[
      'segmentLengths'
    ] as number[]
    const interior = long.slice(0, -1)
    const meanLength = interior.reduce((a, b) => a + b, 0) / interior.length
    expect(Math.abs(meanLength - 50) / 50).toBeLessThan(0.15)
  })

  it('gives every regime the same mean and variance with the rhythm alone differing: the crossing rate follows the period', () => {
    const noisy = generate(oscillatorRegimes, { key: key(3), knobs: { ...knobs, length: 20000, noise: 0.1 } })
    const nx = flat(noisy.data.x)
    const ny = flat(noisy.data.y)
    for (let r = 0; r < 3; r++) {
      const values = nx.filter((_, t) => ny[t] === r)
      const mean = values.reduce((a, b) => a + b, 0) / values.length
      const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length
      expect(Math.abs(mean)).toBeLessThan(0.08)
      expect(Math.abs(variance - (1.5 * 1.5) / 2 - 0.01)).toBeLessThan(0.12)
    }
    // Zero crossings per step inside the noiseless series, by regime: about 2 / period.
    const crossings = [0, 0, 0]
    const steps = [0, 0, 0]
    starts.forEach((s, j) => {
      const r = regimes[j] as number
      for (let t = s + 1; t < Math.min(s + (lengths[j] as number), 3000); t++) {
        steps[r] = (steps[r] as number) + 1
        if (Math.sign(x[t] as number) !== Math.sign(x[t - 1] as number)) crossings[r] = (crossings[r] as number) + 1
      }
    })
    for (let r = 0; r < 3; r++)
      expect(Math.abs((crossings[r] as number) / (steps[r] as number) - 2 / (periods[r] as number))).toBeLessThan(0.04)
  })

  it('is repeatable for a key and refuses knobs outside the space', () => {
    const again = generate(oscillatorRegimes, { key: key(1), knobs })
    expect(flat(again.data.x)).toEqual(x)
    expect(() => generate(oscillatorRegimes, { key: key(0), knobs: { regimes: 1 } })).toThrow(/outside/)
  })
})
