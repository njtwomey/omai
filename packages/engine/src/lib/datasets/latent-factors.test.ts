import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { latentFactors } from './index.ts'

type Extra = {
  render: (levels: Tensor) => Tensor
  sampleWithFixed: (
    k: ReturnType<typeof key>,
    n: number,
    factor: string,
    level: number,
  ) => { images: Tensor; levels: Tensor }
  levelCounts: number[]
}

const knobs = { n: 60, size: 24, positionLevels: 8, scaleLevels: 4, orientationLevels: 8 }
const made = generate(latentFactors, { key: key(1), knobs })
const extra = made.truth.extra as unknown as Extra
const rows = (levels: number[][]): Tensor => tensor(levels, { dtype: 'int32' })
const pixelsOf = (images: Tensor, i: number, size = 24): number[] =>
  Array.from(toFlat(images)).slice(i * size * size, (i + 1) * size * size)
/** The mass, centre and second moments of image `i`. */
function moments(images: Tensor, i: number, size = 24): { mass: number; x: number; y: number; vx: number; vy: number } {
  const p = pixelsOf(images, i, size)
  const mass = p.reduce((a, b) => a + b, 0)
  let [x, y] = [0, 0]
  p.forEach((v, j) => {
    x += (v * ((j % size) + 0.5)) / mass
    y += (v * (Math.floor(j / size) + 0.5)) / mass
  })
  let [vx, vy] = [0, 0]
  p.forEach((v, j) => {
    vx += (v * ((j % size) + 0.5 - x) ** 2) / mass
    vy += (v * (Math.floor(j / size) + 0.5 - y) ** 2) / mass
  })
  return { mass, x, y, vx, vy }
}

describe('latentFactors', () => {
  it('has images in [0, 1], one level per factor within its range, and a renderer that reproduces the images', () => {
    expect(made.data.images.shape).toEqual([60, 24, 24, 1])
    const levels = (made.truth.latents ?? {})['levels'] as Tensor
    expect(levels.shape).toEqual([60, 4])
    const table = toArray(levels) as number[][]
    for (const row of table)
      for (const [j, v] of row.entries()) expect(v >= 0 && v < (extra.levelCounts[j] as number)).toBe(true)
    // Every level of every factor occurs among 60 draws.
    for (let j = 0; j < 4; j++) expect(new Set(table.map((r) => r[j])).size).toBe(extra.levelCounts[j])
    expect(Array.from(toFlat(extra.render(levels)))).toEqual(Array.from(toFlat(made.data.images)))
    for (const v of toFlat(made.data.images)) {
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThanOrEqual(1 + 1e-12)
    }
  })

  it('puts the blob at the grid position of the levels, 0.25 + 0.5 level / 7 of the side', () => {
    const out = extra.render(
      rows([
        [0, 0, 0, 0],
        [7, 7, 0, 0],
        [3, 4, 0, 0],
      ]),
    )
    for (const [i, [xi, yi]] of (
      [
        [0, 0],
        [7, 7],
        [3, 4],
      ] as const
    ).entries()) {
      const m = moments(out, i)
      expect(m.x).toBeCloseTo((0.25 + (0.5 * xi) / 7) * 24, 1)
      expect(m.y).toBeCloseTo((0.25 + (0.5 * yi) / 7) * 24, 1)
    }
  })

  it('grows with the scale level, and an orientation of 0 spreads along x and a quarter turn along y', () => {
    const scales = extra.render(
      rows([
        [3, 3, 0, 0],
        [3, 3, 1, 0],
        [3, 3, 2, 0],
        [3, 3, 3, 0],
      ]),
    )
    const mass = [0, 1, 2, 3].map((i) => moments(scales, i).mass)
    expect(mass[0] as number).toBeLessThan(mass[1] as number)
    expect(mass[1] as number).toBeLessThan(mass[2] as number)
    expect(mass[2] as number).toBeLessThan(mass[3] as number)
    const turned = extra.render(
      rows([
        [3, 3, 2, 0],
        [3, 3, 2, 4],
        [3, 3, 2, 2],
      ]),
    )
    const [flat0, quarter, eighth] = [moments(turned, 0), moments(turned, 1), moments(turned, 2)]
    // Level 0 is angle 0 (long axis along x), level 4 of 8 is pi / 2 (along y), level 2 is pi / 4 (diagonal, equal spread).
    expect(flat0.vx).toBeGreaterThan(2 * flat0.vy)
    expect(quarter.vy).toBeGreaterThan(2 * quarter.vx)
    expect(Math.abs(eighth.vx - eighth.vy) / (eighth.vx + eighth.vy)).toBeLessThan(0.05)
  })

  it('holds one factor at a level in sampleWithFixed, lets the others vary, and renders the same images as render', () => {
    const { images, levels } = extra.sampleWithFixed(key(2), 40, 'scale', 2)
    const table = toArray(levels) as number[][]
    expect(table.every((r) => r[2] === 2)).toBe(true)
    expect(new Set(table.map((r) => r[0])).size).toBeGreaterThan(3)
    expect(Array.from(toFlat(images))).toEqual(Array.from(toFlat(extra.render(levels))))
    expect(() => extra.sampleWithFixed(key(0), 3, 'colour', 0)).toThrow(/unknown factor/)
    expect(() => extra.sampleWithFixed(key(0), 3, 'scale', 4)).toThrow(/outside/)
  })

  it('renders soft-edged rectangles, and one level of a factor puts the shape at the middle', () => {
    const squares = generate(latentFactors, {
      key: key(3),
      knobs: { ...knobs, n: 8, render: 'square', positionLevels: 1 },
    })
    const m = moments(squares.data.images, 0)
    expect(Math.abs(m.x - 12)).toBeLessThan(0.6)
    expect(Math.abs(m.y - 12)).toBeLessThan(0.6)
    expect(Math.max(...toFlat(squares.data.images))).toBeGreaterThan(0.99)
    expect(Array.from(toFlat(squares.data.images)).every((v) => v >= 0 && v <= 1 + 1e-12)).toBe(true)
    expect(() => generate(latentFactors, { key: key(0), knobs: { positionLevels: 0 } })).toThrow(/outside/)
  })
})
