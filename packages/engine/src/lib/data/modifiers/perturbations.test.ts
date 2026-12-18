import { describe, expect, it } from 'vitest'
import { blobs } from '../../datasets/index.ts'
import { key } from '../../random/index.ts'
import { tensor, toArray, toFlat, type Value } from '../../tensor/index.ts'
import { asGenerated, type Generated, generate } from '../generator.ts'
import { builtinModifiers } from '../recipes.ts'
import type { ClassificationData } from '../schema/tabular.ts'
import { xy } from '../tensors.ts'
import { withFeatureDropout, withInputJitter, withLinearTransform } from './perturbations.ts'

const blobsData = (n = 300, seed = 1): Generated<ClassificationData> =>
  generate(blobs, { knobs: { n, centers: 3, nFeatures: 3 }, key: key(seed) })

describe('withLinearTransform', () => {
  it('maps each row by M x + b, on the columns asked for only', () => {
    const base = asGenerated(xy([[1, 2, 5]], [0]))
    const g = withLinearTransform(base, {
      matrix: [
        [2, 0],
        [1, 1],
      ],
      offset: [10, 20],
      columns: [0, 1],
    })
    expect(toFlat(g.data.x)).toEqual([12, 23, 5])
    expect(toFlat((g.truth.latents ?? {})['untransformed'] as never)).toEqual([1, 2, 5])
  })

  it('keeps the posterior exact: the transformed posterior at the new features is the old one at the old', () => {
    const g = blobsData()
    const m = [
      [0.5, -1, 0],
      [1, 2, 0.3],
      [0, 0.4, 3],
    ]
    const t = withLinearTransform(g, { matrix: m, offset: [1, -1, 0.5] })
    const before = toFlat(g.truth.posterior?.(g.data.x) as never)
    const after = toFlat(t.truth.posterior?.(t.data.x) as never)
    for (const [i, v] of before.entries()) expect(after[i] as number).toBeCloseTo(v, 10)
  })

  it('adds the constant log |det M| to the density, so the density integrates the same', () => {
    const g = blobsData()
    const m = [
      [2, 0, 0],
      [0, 3, 0],
      [0, 0, 0.5],
    ]
    const t = withLinearTransform(g, { matrix: m })
    const x = g.data.x
    const y = g.data.y
    const logBefore = toFlat(g.truth.logProb?.(x, y) as never)
    const logAfter = toFlat(t.truth.logProb?.(t.data.x, y) as never)
    for (const [i, v] of logBefore.entries()) expect(logAfter[i] as number).toBeCloseTo(v - Math.log(3), 10)
  })

  it('refuses a singular matrix, one of the wrong size, and an offset of the wrong length', () => {
    const base = asGenerated(xy([[1, 2]], [0]))
    expect(() =>
      withLinearTransform(base, {
        matrix: [
          [1, 2],
          [2, 4],
        ],
      }),
    ).toThrow()
    expect(() =>
      withLinearTransform(base, {
        matrix: [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
      }),
    ).toThrow()
    expect(() =>
      withLinearTransform(base, {
        matrix: [
          [1, 0],
          [0, 1],
        ],
        offset: [1],
      }),
    ).toThrow()
  })

  it('is a recipe modifier that rotates and stretches the first two features', () => {
    const base = asGenerated(xy([[1, 0, 7]], [0]))
    const out = builtinModifiers['linearTransform']?.apply(key(0), base, { angle: Math.PI / 2, stretch: 2 })
    const x = toFlat(((out ?? { data: { x: tensor([]) } }).data as { x: never }).x)
    expect(x[0] as number).toBeCloseTo(0, 12)
    expect(x[1] as number).toBeCloseTo(2, 12)
    expect(x[2]).toBe(7)
  })
})

describe('withInputJitter', () => {
  it('adds noise of the scale asked for with mean zero, only to the columns asked for', () => {
    const base = asGenerated(
      xy(tensor(Array.from({ length: 20_000 }, () => [1, 2, 3])), new Array<number>(20_000).fill(0)),
    )
    const g = withInputJitter(base, { scale: 0.5, columns: [0, 2], key: key(1) })
    const rows = toArray(g.data.x) as number[][]
    const resid = (j: number, mean: number): number[] => rows.map((r) => (r[j] as number) - mean)
    for (const [j, mean] of [
      [0, 1],
      [2, 3],
    ] as const) {
      const r = resid(j, mean)
      const m = r.reduce((a, b) => a + b, 0) / r.length
      const sd = Math.sqrt(r.reduce((t, v) => t + (v - m) ** 2, 0) / r.length)
      expect(Math.abs(m)).toBeLessThan(0.02)
      expect(sd).toBeCloseTo(0.5, 1)
    }
    expect(rows.every((r) => r[1] === 2)).toBe(true)
    expect(toFlat((g.truth.latents ?? {})['cleanX'] as never)).toEqual(toFlat(base.data.x))
  })

  it('leaves the data alone at scale 0, repeats for a key, and refuses a negative scale', () => {
    const base = asGenerated(xy([[1, 2]], [0]))
    expect(toFlat(withInputJitter(base, { scale: 0, key: key(1) }).data.x)).toEqual([1, 2])
    const a = toFlat(withInputJitter(base, { scale: 1, key: key(2) }).data.x)
    expect(toFlat(withInputJitter(base, { scale: 1, key: key(2) }).data.x)).toEqual(a)
    expect(toFlat(withInputJitter(base, { scale: 1, key: key(3) }).data.x)).not.toEqual(a)
    expect(() => withInputJitter(base, { scale: -1, key: key(1) })).toThrow()
  })

  it('makes the clean-feature Bayes rule worse on the jittered features, more so with more jitter', () => {
    const g = blobsData(3000, 4)
    const y = toFlat(g.data.y)
    const posterior = g.truth.posterior as (x: Value) => Value
    const accuracy = (x: Value): number => {
      const p = toArray(posterior(x)) as number[][]
      return p.filter((r, i) => r.indexOf(Math.max(...r)) === y[i]).length / y.length
    }
    const clean = accuracy(g.data.x)
    const small = accuracy(withInputJitter(g, { scale: 3, key: key(5) }).data.x)
    const large = accuracy(withInputJitter(g, { scale: 10, key: key(5) }).data.x)
    expect(clean).toBeGreaterThanOrEqual(small)
    expect(small).toBeGreaterThan(large + 0.1)
  })
})

describe('withFeatureDropout', () => {
  const ones = (n: number): ReturnType<typeof asGenerated> =>
    asGenerated(xy(tensor(Array.from({ length: n }, () => [1, 1, 1])), new Array<number>(n).fill(0)))

  it('zeroes about the rate of the values, exactly those the mask in the truth marks, in the columns asked for only', () => {
    const g = withFeatureDropout(ones(20_000) as never, { rate: 0.3, columns: [0, 1], key: key(1) })
    const rows = toArray(g.data.x) as number[][]
    const mask = toArray((g.truth.latents ?? {})['dropped'] as never) as number[][]
    for (const j of [0, 1]) {
      expect(rows.filter((r) => r[j] === 0).length / rows.length).toBeCloseTo(0.3, 1)
      for (const [i, r] of rows.entries()) expect(r[j] === 0).toBe((mask[i] as number[])[j] === 1)
    }
    expect(rows.every((r) => r[2] === 1)).toBe(true)
    expect(mask.every((r) => r[2] === 0)).toBe(true)
  })

  it('keeps the mean when rescaling, and is the identity at rate 0 and all zero at rate 1', () => {
    const g = withFeatureDropout(ones(20_000) as never, { rate: 0.4, rescale: true, key: key(2) })
    const flat = toFlat(g.data.x)
    expect(flat.reduce((a, b) => a + b, 0) / flat.length).toBeCloseTo(1, 1)
    expect(new Set(flat)).toEqual(new Set([0, 1 / 0.6]))
    expect(toFlat(withFeatureDropout(ones(5) as never, { rate: 0, key: key(3) }).data.x).every((v) => v === 1)).toBe(
      true,
    )
    expect(toFlat(withFeatureDropout(ones(5) as never, { rate: 1, key: key(3) }).data.x).every((v) => v === 0)).toBe(
      true,
    )
    expect(() => withFeatureDropout(ones(5) as never, { rate: 1, rescale: true, key: key(3) })).toThrow()
    expect(() => withFeatureDropout(ones(5) as never, { rate: 1.5, key: key(3) })).toThrow()
  })

  it('is a recipe modifier, registered with the others', () => {
    for (const name of ['linearTransform', 'inputJitter', 'featureDropout'])
      expect(builtinModifiers[name]?.name).toBe(name)
  })
})
