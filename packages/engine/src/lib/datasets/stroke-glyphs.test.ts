import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { arange, toArray, toFlat } from '../tensor/index.ts'
import { strokeGlyphs } from './stroke-glyphs.ts'

const make = (knobs: Record<string, number>, seed = 1): ReturnType<typeof generate<never>> =>
  generate(strokeGlyphs as never, { knobs, key: key(seed) })

const latent = (truth: { latents?: Readonly<Record<string, unknown>> }, name: string): never =>
  (truth.latents ?? {})[name] as never

describe('strokeGlyphs', () => {
  it('has equal classes of images with pixels between 0 and 1', () => {
    const g = generate(strokeGlyphs, { knobs: { perClass: 7, classes: 4, size: 12 }, key: key(1) })
    expect(g.data.images.shape).toEqual([28, 12, 12, 1])
    const labels = toFlat(g.data.labels as never)
    for (const c of [0, 1, 2, 3]) expect(labels.filter((v) => v === c)).toHaveLength(7)
    expect(g.data.classes).toEqual(['0', '1', '2', '3'])
    expect(toFlat(g.data.images).every((v) => v >= 0 && v <= 1)).toBe(true)
  })

  it('draws every image of a class the same without variation or noise, and the classes differently', () => {
    const g = generate(strokeGlyphs, {
      knobs: { perClass: 3, classes: 10, size: 16, jitter: 0, noise: 0 },
      key: key(2),
    })
    const pixels = toArray(g.data.images) as number[][][][]
    const labels = toFlat(g.data.labels as never)
    const flat = pixels.map((im) => im.flat(2))
    const firstOf = (c: number): number[] => flat[labels.indexOf(c)] as number[]
    for (const [i, im] of flat.entries()) expect(im).toEqual(firstOf(labels[i] as number))
    for (const a of [0, 1, 2, 3, 4, 5, 6, 7, 8]) {
      const l1 = firstOf(a).reduce((t, v, i) => t + Math.abs(v - (firstOf(a + 1)[i] as number)), 0)
      expect(l1, `${a} and ${a + 1}`).toBeGreaterThan(5)
    }
    expect(toFlat(g.data.images)).toEqual(toFlat(latent(g.truth, 'clean')))
  })

  it('has ink where the path in the truth goes: the pixel of every control point is inked', () => {
    const g = generate(strokeGlyphs, {
      knobs: { perClass: 10, classes: 10, size: 32, jitter: 0.5, noise: 0 },
      key: key(3),
    })
    const paths = toArray(latent(g.truth, 'paths')) as number[][][]
    const clean = toArray(latent(g.truth, 'clean')) as number[][][][]
    const labels = toFlat(g.data.labels as never)
    const counts = (g.truth.extra as { pointCounts: number[] }).pointCounts
    let checked = 0
    for (const [i, path] of paths.entries()) {
      for (const [v, [x, y]] of (path.slice(0, counts[labels[i] as number]) as [number, number][]).entries()) {
        const [col, row] = [Math.floor(x * 32), Math.floor(y * 32)]
        if (col < 0 || col > 31 || row < 0 || row > 31) continue
        expect(((clean[i] as number[][][])[row] as number[][])[col]?.[0], `image ${i} point ${v}`).toBeGreaterThan(0.4)
        checked++
      }
    }
    expect(checked).toBeGreaterThan(500)
  })

  it('has padded points equal to the last point of the path, and templates of the classes', () => {
    const g = generate(strokeGlyphs, { knobs: { perClass: 2, classes: 10 }, key: key(4) })
    const extra = g.truth.extra as { templates: never; pointCounts: number[] }
    expect((extra.templates as { shape: number[] }).shape).toEqual([10, 9, 2])
    const templates = toArray(extra.templates) as number[][][]
    for (const [c, t] of templates.entries()) {
      const count = extra.pointCounts[c] as number
      for (let p = count; p < 9; p++) expect(t[p]).toEqual(t[count - 1])
    }
    const paths = toArray(latent(g.truth, 'paths')) as number[][][]
    const labels = toFlat(g.data.labels as never)
    for (const [i, path] of paths.entries()) {
      const count = extra.pointCounts[labels[i] as number] as number
      for (let p = count; p < 9; p++) expect(path[p]).toEqual(path[count - 1])
    }
  })

  it('has the ink of a pen along its path: the area is about the path length times the width', () => {
    const side = 24
    const g = generate(strokeGlyphs, {
      knobs: { perClass: 60, classes: 10, size: side, jitter: 1, noise: 0 },
      key: key(5),
    })
    const paths = toArray(latent(g.truth, 'paths')) as number[][][]
    const width = toFlat(latent(g.truth, 'penWidth'))
    const ink = (toArray(latent(g.truth, 'clean')) as number[][][][]).map((im) => im.flat(2).reduce((a, b) => a + b, 0))
    const ratios = paths.map((path, i) => {
      let length = 0
      for (let p = 1; p < path.length; p++) {
        const [a, b] = [path[p - 1] as number[], path[p] as number[]]
        length += Math.hypot((b[0] as number) - (a[0] as number), (b[1] as number) - (a[1] as number))
      }
      return (ink[i] as number) / side ** 2 / (length * (width[i] as number))
    })
    const mean = ratios.reduce((a, b) => a + b, 0) / ratios.length
    expect(mean).toBeGreaterThan(0.8)
    expect(mean).toBeLessThan(1.25)
    expect(Math.min(...ratios)).toBeGreaterThan(0.5)
    expect(Math.max(...ratios)).toBeLessThan(1.6)
  })

  it('is learnable by a nearest-centroid classifier on the pixels, and not with the labels shuffled', () => {
    const g = generate(strokeGlyphs, {
      knobs: { perClass: 60, classes: 10, size: 16, jitter: 0.5, noise: 0.05 },
      key: key(6),
    })
    const x = (toArray(g.data.images) as number[][][][]).map((im) => im.flat(2))
    const y = toFlat(g.data.labels as never)
    const accuracy = (labels: readonly number[]): number => {
      const train = x.map((_, i) => i).filter((i) => i % 3 !== 0)
      const test = x.map((_, i) => i).filter((i) => i % 3 === 0)
      const centroids = toFlat(arange(10)).map((c) => {
        const members = train.filter((i) => labels[i] === c)
        return (x[0] as number[]).map(
          (_, j) => members.reduce((t, i) => t + ((x[i] as number[])[j] as number), 0) / members.length,
        )
      })
      let right = 0
      for (const i of test) {
        const d = centroids.map((m) => m.reduce((t, v, j) => t + (v - ((x[i] as number[])[j] as number)) ** 2, 0))
        if (d.indexOf(Math.min(...d)) === y[i]) right++
      }
      return right / test.length
    }
    expect(accuracy(y)).toBeGreaterThan(0.8)
    expect(accuracy(y.map((_, i) => y[(i * 7 + 3) % y.length] as number))).toBeLessThan(0.25)
  })

  it('is the same for the same key', () => {
    const a = make({ perClass: 3, classes: 3 }, 9)
    const b = make({ perClass: 3, classes: 3 }, 9)
    expect(toFlat((a.data as never as { images: never }).images)).toEqual(
      toFlat((b.data as never as { images: never }).images),
    )
  })
})
