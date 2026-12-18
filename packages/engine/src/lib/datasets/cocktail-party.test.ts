import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { matmul, mean, square, sub, type Tensor, toArray, toFlat, transpose } from '../tensor/index.ts'
import { cocktailParty, cocktailPartySources } from './cocktail-party.ts'

const made = (seed: number, knobs: Record<string, number> = {}) =>
  generate(cocktailParty, { key: key(seed), knobs: { n: 8000, sources: 3, microphones: 3, ...knobs } })

const extraOf = (truth: { extra?: Readonly<Record<string, unknown>> }, name: string): Tensor =>
  (truth.extra ?? {})[name] as Tensor

const kurtosis = (v: readonly number[]): number => {
  const m = v.reduce((s, x) => s + x, 0) / v.length
  const s2 = v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length
  return v.reduce((s, x) => s + (x - m) ** 4, 0) / v.length / (s2 * s2) - 3
}

describe('cocktailParty', () => {
  it('has the sources standardised and not Gaussian, and nearly uncorrelated', () => {
    const { sources, kinds } = cocktailPartySources(key(1), 8000, 3)
    expect(kinds).toEqual(['voice', 'melody', 'percussion'])
    const rows = toArray(sources) as number[][]
    const column = (j: number): number[] => rows.map((r) => r[j] as number)
    for (let j = 0; j < 3; j++) {
      const c = column(j)
      expect(c.reduce((s, v) => s + v, 0) / c.length).toBeCloseTo(0, 9)
      expect(c.reduce((s, v) => s + v * v, 0) / c.length).toBeCloseTo(1, 9)
    }
    // The voice is gated and the percussion is bursts of noise: both have heavy tails or a spike at zero.
    expect(Math.abs(kurtosis(column(0)))).toBeGreaterThan(0.3)
    expect(kurtosis(column(2))).toBeGreaterThan(3)
    for (const [a, b] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ] as const) {
      const r = column(a).reduce((s, v, i) => s + v * (column(b)[i] as number), 0) / 8000
      expect(Math.abs(r)).toBeLessThan(0.15)
    }
  })

  it('mixes the sources by the distance gains and the unmixing recovers them exactly', () => {
    const { data, truth } = made(2, { sources: 3, microphones: 5 })
    expect(data.x.shape).toEqual([8000, 5])
    expect(data.y.shape).toEqual([8000, 3])
    const mixing = extraOf(truth, 'mixing')
    const unmixing = extraOf(truth, 'unmixing')
    expect(mixing.shape).toEqual([5, 3])
    expect(unmixing.shape).toEqual([3, 5])
    const again = matmul(data.y, transpose(mixing))
    expect(Math.max(...toFlat(sub(data.x, again)).map(Math.abs))).toBeLessThan(1e-9)
    const back = matmul(data.x, transpose(unmixing))
    expect(Math.max(...toFlat(sub(back, data.y)).map(Math.abs))).toBeLessThan(1e-8)
  })

  it('the gain is one over the distance plus a tenth, and a microphone near a source hears it most', () => {
    const { truth } = made(3, { sources: 3, microphones: 3 })
    const mixing = toArray(extraOf(truth, 'mixing')) as number[][]
    const speakers = toArray(extraOf(truth, 'speakers')) as number[][]
    const mics = toArray(extraOf(truth, 'microphones')) as number[][]
    for (let m = 0; m < 3; m++)
      for (let s = 0; s < 3; s++) {
        const d = Math.hypot(
          (mics[m]?.[0] as number) - (speakers[s]?.[0] as number),
          (mics[m]?.[1] as number) - (speakers[s]?.[1] as number),
        )
        expect(mixing[m]?.[s]).toBeCloseTo(1 / (d + 0.1), 10)
      }
  })

  it('adds the noise to the microphones and records it', () => {
    const quiet = made(4)
    const loud = made(4, { noise: 0.5 })
    const diff = sub(loud.data.x, quiet.data.x)
    expect(Math.sqrt(toFlat(mean(square(diff), 0)).reduce((s, v) => s + v, 0) / 3)).toBeCloseTo(0.5, 1)
    expect(loud.truth.noiseScale).toBe(0.5)
    expect((loud.truth.extra ?? {})['kinds']).toEqual(['voice', 'melody', 'percussion'])
  })

  it('keeps the sampling rate, which changes the pitch of the sources', () => {
    const slow = made(4, { rate: 16000 })
    expect((slow.truth.extra ?? {})['samplingRate']).toBe(16000)
    expect(toFlat(slow.data.y)).not.toEqual(toFlat(made(4).data.y))
  })

  it('refuses fewer microphones than sources', () => {
    expect(() => made(5, { sources: 4, microphones: 3 })).toThrow(/cannot separate/)
  })

  it('is the same for the same key', () => {
    expect(toFlat(made(6).data.x)).toEqual(toFlat(made(6).data.x))
    expect(toFlat(made(7).data.x)).not.toEqual(toFlat(made(6).data.x))
  })
})
