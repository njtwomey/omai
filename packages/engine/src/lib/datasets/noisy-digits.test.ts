import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toFlat, zeros } from '../tensor/index.ts'
import { CORRUPTIONS, corruptImages, noisyDigits } from './noisy-digits.ts'

const made = (kind: string, level: number, seed = 1, perClass = 30) =>
  generate(noisyDigits, { key: key(seed), knobs: { perClass, classes: 10, size: 16, kind, level } })

const part = (truth: { latents?: Readonly<Record<string, unknown>> }, name: string): number[] =>
  toFlat((truth.latents ?? {})[name] as Tensor)

const mean = (v: readonly number[]): number => v.reduce((s, x) => s + x, 0) / Math.max(1, v.length)

describe('noisyDigits', () => {
  it('keeps the clean digits whatever the corruption, and a level of zero leaves them alone', () => {
    for (const kind of CORRUPTIONS) {
      const { data, truth } = made(kind, 0)
      expect(toFlat(data.images)).toEqual(part(truth, 'clean'))
      expect(data.images.shape).toEqual([300, 16, 16, 1])
    }
  })

  it('has the digits of strokeGlyphs: balanced classes and the pen paths in the truth', () => {
    const { data, truth } = made('gaussian', 0.2)
    const labels = toFlat(data.labels as Tensor)
    for (let d = 0; d < 10; d++) expect(labels.filter((l) => l === d).length).toBe(30)
    expect((truth.latents ?? {})['paths']).toBeDefined()
    expect(truth.noiseScale).toBe(0.2)
    expect((truth.extra ?? {})['kind']).toBe('gaussian')
  })

  it('gaussian noise lifts the clipped background by sigma over sqrt(2 pi)', () => {
    const { truth, data } = made('gaussian', 0.2, 2)
    const clean = part(truth, 'clean')
    const noisy = toFlat(data.images)
    const background = noisy.filter((_, i) => clean[i] === 0)
    expect(background.length).toBeGreaterThan(20000)
    expect(mean(background)).toBeCloseTo(0.2 / Math.sqrt(2 * Math.PI), 2)
    expect(Math.min(...noisy)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...noisy)).toBeLessThanOrEqual(1)
    // The corruption in the truth is what was added.
    part(truth, 'corruption').forEach((c, i) => {
      expect((clean[i] as number) + c).toBeCloseTo(noisy[i] as number, 12)
    })
  })

  it('salt and pepper sets the asked fraction of pixels to 0 or 1 in equal parts and leaves the rest', () => {
    const { truth, data } = made('saltPepper', 0.2, 3)
    const clean = part(truth, 'clean')
    const noisy = toFlat(data.images)
    const touched = part(truth, 'touched')
    expect(mean(touched)).toBeCloseTo(0.2, 2)
    let ones = 0
    let zeros = 0
    noisy.forEach((v, i) => {
      if (touched[i] === 0) expect(v).toBe(clean[i])
      else if (v === 1) ones++
      else {
        expect(v).toBe(0)
        zeros++
      }
    })
    expect(Math.abs(ones - zeros) / (ones + zeros)).toBeLessThan(0.05)
  })

  it('speckle leaves the background alone and scales the noise with the pixel', () => {
    const { truth, data } = made('speckle', 0.2, 4)
    const clean = part(truth, 'clean')
    const noisy = toFlat(data.images)
    clean.forEach((c, i) => {
      if (c === 0) expect(noisy[i]).toBe(0)
    })
    const mid = clean.map((c, i) => [c, noisy[i] as number] as const).filter(([c]) => c > 0.4 && c < 0.6)
    expect(mid.length).toBeGreaterThan(200)
    const relative = mid.map(([c, v]) => v / c - 1)
    expect(Math.sqrt(mean(relative.map((r) => r * r)))).toBeCloseTo(0.2, 1)
  })

  it('occlusion blanks one square per image of the asked side', () => {
    const { truth, data } = made('occlusion', 0.5, 5)
    const touched = part(truth, 'touched')
    const noisy = toFlat(data.images)
    const clean = part(truth, 'clean')
    for (let i = 0; i < 300; i++) {
      const block = touched.slice(i * 256, (i + 1) * 256)
      expect(block.reduce((s, v) => s + v, 0)).toBe(64)
      block.forEach((t, p) => {
        if (t === 1) expect(noisy[i * 256 + p]).toBe(0)
        else expect(noisy[i * 256 + p]).toBe(clean[i * 256 + p])
      })
    }
  })

  it('is the same for the same key', () => {
    expect(toFlat(made('speckle', 0.3, 6).data.images)).toEqual(toFlat(made('speckle', 0.3, 6).data.images))
  })
})

describe('corruptImages', () => {
  it('refuses images that are not four-dimensional and a negative level', () => {
    expect(() => corruptImages(key(0), zeros([4, 4]), 'gaussian', 0.1)).toThrow(/expected/)
    expect(() => corruptImages(key(0), zeros([1, 4, 4, 1]), 'gaussian', -1)).toThrow(/negative/)
  })

  it('fits an occluder as large as the image', () => {
    const { touched } = corruptImages(key(1), zeros([3, 6, 6, 1]), 'occlusion', 1)
    expect(toFlat(touched).every((v) => v === 1)).toBe(true)
  })
})
