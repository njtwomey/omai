import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { arange, item, mul, sum, toFlat, type Value } from '../../tensor/index.ts'
import { applyRotary, type RopeScaling, rotaryAngles, rotaryFrequencies, yarnAttentionScale } from './positional.ts'

const maxRelative = (a: readonly number[], b: readonly number[]): number => {
  expect(a.length).toBe(b.length)
  return a.reduce((m, v, i) => Math.max(m, Math.abs(v - (b[i] as number)) / Math.abs(b[i] as number)), 0)
}

/** The frequencies theta_i = base^(-2i / d), written out. */
const plain = (dim: number, base: number): number[] => {
  const out: number[] = []
  for (let i = 0; i < dim / 2; i++) out.push(base ** ((-2 * i) / dim))
  return out
}

describe('rotaryFrequencies', () => {
  it('is base^(-2i / d) without scaling, and every kind with a factor of 1 gives that back', () => {
    const want = plain(16, 500)
    expect(maxRelative(toFlat(rotaryFrequencies(16, { base: 500 })), want)).toBeLessThan(1e-14)
    const kinds: RopeScaling[] = [
      { kind: 'linear', factor: 1 },
      { kind: 'ntk', factor: 1 },
      { kind: 'yarn', factor: 1, originalLength: 256 },
      { kind: 'llama3', factor: 1, originalLength: 256 },
    ]
    for (const scaling of kinds)
      expect(maxRelative(toFlat(rotaryFrequencies(16, { base: 500, scaling })), want)).toBeLessThan(1e-14)
  })

  it('divides every frequency by the factor for linear scaling, as dividing the positions does', () => {
    const base = plain(8, 10000)
    const scaled = toFlat(rotaryFrequencies(8, { scaling: { kind: 'linear', factor: 4 } }))
    expect(
      maxRelative(
        scaled,
        base.map((t) => t / 4),
      ),
    ).toBeLessThan(1e-15)
    const viaScale = rotaryAngles(5, 8, { scale: 4 })
    const viaScaling = rotaryAngles(5, 8, { scaling: { kind: 'linear', factor: 4 } })
    const diff = (a: Value, b: Value): number =>
      Math.max(...toFlat(a).map((v, i) => Math.abs(v - (toFlat(b)[i] as number))))
    expect(diff(viaScale.cos, viaScaling.cos)).toBeLessThan(1e-14)
    expect(diff(viaScale.sin, viaScaling.sin)).toBeLessThan(1e-14)
  })

  it('moves the NTK-aware base: theta_i s^(-2i / (d - 2)), the first pair unchanged and the last divided by s', () => {
    const dim = 16
    const factor = 8
    const base = plain(dim, 10000)
    const got = toFlat(rotaryFrequencies(dim, { scaling: { kind: 'ntk', factor } }))
    for (let i = 0; i < dim / 2; i++)
      expect(Math.abs((got[i] as number) / ((base[i] as number) * factor ** ((-2 * i) / (dim - 2))) - 1)).toBeLessThan(
        1e-13,
      )
    expect(got[0]).toBe(1)
    expect(Math.abs((got[7] as number) / ((base[7] as number) / factor) - 1)).toBeLessThan(1e-13)
  })

  it('follows the YaRN ramp over the rotations in the original context, in all three regimes', () => {
    const [dim, base, factor, originalLength, alpha, beta] = [16, 10000, 4, 256, 1, 32]
    const theta = plain(dim, base)
    const got = toFlat(rotaryFrequencies(dim, { scaling: { kind: 'yarn', factor, originalLength } }))
    const regimes = new Set<string>()
    theta.forEach((t, i) => {
      const r = (originalLength * t) / (2 * Math.PI)
      let want: number
      if (r >= beta) {
        want = t
        regimes.add('kept')
      } else if (r <= alpha) {
        want = t / factor
        regimes.add('interpolated')
      } else {
        const gamma = (r - alpha) / (beta - alpha)
        want = (1 - gamma) * (t / factor) + gamma * t
        regimes.add('mixed')
      }
      expect(Math.abs((got[i] as number) / want - 1)).toBeLessThan(1e-13)
    })
    expect([...regimes].sort()).toEqual(['interpolated', 'kept', 'mixed'])
    // The cut-offs can be moved.
    const moved = toFlat(
      rotaryFrequencies(dim, { scaling: { kind: 'yarn', factor, originalLength, alpha: 2, beta: 8 } }),
    )
    expect(moved).not.toEqual(got)
  })

  it('follows the Llama 3.1 rule, written out by wavelengths as the reference implementation does', () => {
    const [dim, base, factor, originalLength, low, high] = [128, 500000, 8, 8192, 1, 4]
    const theta = plain(dim, base)
    const got = toFlat(rotaryFrequencies(dim, { base, scaling: { kind: 'llama3', factor, originalLength } }))
    const lowWavelength = originalLength / low
    const highWavelength = originalLength / high
    let kept = 0
    let divided = 0
    let mixed = 0
    theta.forEach((t, i) => {
      const wavelength = (2 * Math.PI) / t
      let want: number
      if (wavelength < highWavelength) {
        want = t
        kept++
      } else if (wavelength > lowWavelength) {
        want = t / factor
        divided++
      } else {
        const smooth = (originalLength / wavelength - low) / (high - low)
        want = (1 - smooth) * (t / factor) + smooth * t
        mixed++
      }
      expect(Math.abs((got[i] as number) / want - 1)).toBeLessThan(1e-13)
    })
    expect(kept).toBeGreaterThan(10)
    expect(divided).toBeGreaterThan(10)
    expect(mixed).toBeGreaterThan(3)
    // The same ramp as YaRN's with the same cut-offs.
    const yarn = toFlat(
      rotaryFrequencies(dim, { base, scaling: { kind: 'yarn', factor, originalLength, alpha: low, beta: high } }),
    )
    expect(maxRelative(yarn, got)).toBeLessThan(1e-15)
  })

  it('reaches the same angles at the extended length as the original at the original length', () => {
    const linear: RopeScaling = { kind: 'linear', factor: 2 }
    // Linear interpolation: position 64 under factor 2 has the angles position 32 has without scaling.
    const scaled = toFlat(rotaryAngles(1, 8, { positions: [64], scaling: linear }).sin)
    const original = toFlat(rotaryAngles(1, 8, { positions: [32] }).sin)
    expect(Math.max(...scaled.map((v, i) => Math.abs(v - (original[i] as number))))).toBeLessThan(1e-13)
    // So q . k at positions (70, 6) under factor 2 is q . k at (35, 3) without.
    const q = normal(key(1), [1, 8])
    const k = normal(key(2), [1, 8])
    const rotate = (x: Value, p: number, scaling?: RopeScaling): Value =>
      applyRotary(x, rotaryAngles(1, 8, { positions: [p], ...(scaling === undefined ? {} : { scaling }) }))
    const extended = item(sum(mul(rotate(q, 70, linear), rotate(k, 6, linear))))
    const trained = item(sum(mul(rotate(q, 35), rotate(k, 3))))
    expect(Math.abs(extended - trained)).toBeLessThan(1e-12)
  })

  it('gives the angle table p theta_i for positions from an offset or as a tensor', () => {
    const scaling: RopeScaling = { kind: 'ntk', factor: 3 }
    const theta = toFlat(rotaryFrequencies(6, { base: 50, scaling }))
    const fromOffset = rotaryAngles(3, 6, { base: 50, offset: 4, scaling })
    const fromTensor = rotaryAngles(0, 6, { base: 50, scaling, positions: arange(4, 7) })
    expect(fromOffset.cos.shape).toEqual([3, 3])
    expect(toFlat(fromTensor.cos)).toEqual(toFlat(fromOffset.cos))
    const cos = toFlat(fromOffset.cos)
    const sin = toFlat(fromOffset.sin)
    for (let p = 0; p < 3; p++) {
      for (let i = 0; i < 3; i++) {
        expect(Math.abs((cos[p * 3 + i] as number) - Math.cos((4 + p) * (theta[i] as number)))).toBeLessThan(1e-13)
        expect(Math.abs((sin[p * 3 + i] as number) - Math.sin((4 + p) * (theta[i] as number)))).toBeLessThan(1e-13)
      }
    }
  })

  it('refuses what it cannot make sense of', () => {
    expect(() => rotaryFrequencies(5)).toThrow(/even/)
    expect(() => rotaryFrequencies(8, { scaling: { kind: 'linear', factor: 0 } })).toThrow(/factor must be positive/)
    expect(() => rotaryFrequencies(8, { scaling: { kind: 'ntk', factor: Number.NaN } })).toThrow(
      /factor must be positive/,
    )
    expect(() => rotaryFrequencies(8, { scaling: { kind: 'yarn', factor: 2, originalLength: 0 } })).toThrow(
      /originalLength/,
    )
    expect(() =>
      rotaryFrequencies(8, { scaling: { kind: 'yarn', factor: 2, originalLength: 64, alpha: 4, beta: 4 } }),
    ).toThrow(/lower cut-off below the upper/)
    expect(() =>
      rotaryFrequencies(8, { scaling: { kind: 'llama3', factor: 2, originalLength: 64, lowFreqFactor: 5 } }),
    ).toThrow(/lower cut-off/)
    expect(() => rotaryAngles(2, 8, { scale: 2, scaling: { kind: 'linear', factor: 2 } })).toThrow(/scale or scaling/)
  })
})

describe('yarnAttentionScale', () => {
  it('is (0.1 ln s + 1)^2', () => {
    expect(yarnAttentionScale(1)).toBe(1)
    expect(Math.abs(yarnAttentionScale(8) - (0.1 * Math.log(8) + 1) ** 2)).toBeLessThan(1e-15)
    expect(Math.abs(yarnAttentionScale(Math.exp(10)) - 4)).toBeLessThan(1e-12)
  })
})
