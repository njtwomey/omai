import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { numberSets, shapeClouds } from './sets-and-clouds.ts'

const rows = (x: Value): number[][] => toArray(x) as number[][]

describe('numberSets', () => {
  const independent: Record<string, (v: number[]) => number> = {
    sum: (v) => v.reduce((a, b) => a + b, 0),
    mean: (v) => v.reduce((a, b) => a + b, 0) / v.length,
    max: (v) => Math.max(...v),
    range: (v) => Math.max(...v) - Math.min(...v),
    size: (v) => v.length,
    median: (v) => {
      const s = [...v].sort((a, b) => a - b)
      return s.length % 2 === 1
        ? (s[(s.length - 1) / 2] as number)
        : ((s[s.length / 2 - 1] as number) + (s[s.length / 2] as number)) / 2
    },
    distinct: (v) => new Set(v).size,
  }

  it('pads each set with NaN after its size, and has the target of the numbers in it', () => {
    for (const target of Object.keys(independent)) {
      const { data, truth } = generate(numberSets, {
        knobs: { n: 60, minSize: 2, maxSize: 7, target, digits: target === 'distinct' },
        key: key(1),
      })
      const sizes = toFlat((truth.latents ?? {})['sizes'] as never)
      const y = toFlat(data.y)
      expect(data.x.shape).toEqual([60, 7])
      for (const [i, row] of rows(data.x).entries()) {
        const size = sizes[i] as number
        expect(size).toBeGreaterThanOrEqual(2)
        expect(size).toBeLessThanOrEqual(7)
        expect(row.filter((v) => !Number.isNaN(v))).toHaveLength(size)
        expect(row.slice(0, size).every((v) => !Number.isNaN(v))).toBe(true)
        expect(y[i], `${target} ${i}`).toBeCloseTo(
          (independent[target] as (v: number[]) => number)(row.slice(0, size)),
          12,
        )
      }
    }
  })

  it('gives the same target for any order of the numbers in a set', () => {
    const { data, truth } = generate(numberSets, { knobs: { n: 40, target: 'median' }, key: key(2) })
    const f = truth.regressionFunction as (x: Value) => Value
    const reversed = rows(data.x).map((row) => {
      const present = row.filter((v) => !Number.isNaN(v))
      return [...present.reverse(), ...row.filter((v) => Number.isNaN(v))]
    })
    expect(toFlat(f(tensor(reversed)))).toEqual(toFlat(data.y))
  })

  it('draws digits as whole numbers from 0 to 9, and adds noise of the size asked for', () => {
    const digits = generate(numberSets, { knobs: { n: 100, digits: true, target: 'size' }, key: key(3) })
    for (const v of rows(digits.data.x)
      .flat()
      .filter((v) => !Number.isNaN(v))) {
      expect(Number.isInteger(v)).toBe(true)
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThanOrEqual(9)
    }
    expect(toFlat(digits.data.y)).toEqual(toFlat((digits.truth.latents ?? {})['sizes'] as never))
    const noisy = generate(numberSets, { knobs: { n: 20_000, noise: 0.5 }, key: key(4) })
    const f = noisy.truth.regressionFunction as (x: Value) => Value
    const clean = toFlat(f(noisy.data.x))
    const residual = toFlat(noisy.data.y).map((v, i) => v - (clean[i] as number))
    const sd = Math.sqrt(residual.reduce((t, v) => t + v * v, 0) / residual.length)
    expect(sd).toBeCloseTo(0.5, 1)
    expect(noisy.truth.bayesError).toBe(0.25)
  })
})

describe('shapeClouds', () => {
  const canonical = (data: { x: Value }, truth: { latents?: Readonly<Record<string, unknown>> }): number[][][] => {
    const angle = toFlat((truth.latents ?? {})['angle'] as never)
    const scale = toFlat((truth.latents ?? {})['scale'] as never)
    const shift = rows((truth.latents ?? {})['shift'] as never)
    return rows(data.x).map((row, i) => {
      const [c, s] = [Math.cos(angle[i] as number), Math.sin(angle[i] as number)]
      const cloud: number[][] = []
      for (let j = 0; j < row.length; j += 2) {
        const px = ((row[j] as number) - ((shift[i] as number[])[0] as number)) / (scale[i] as number)
        const py = ((row[j + 1] as number) - ((shift[i] as number[])[1] as number)) / (scale[i] as number)
        cloud.push([c * px + s * py, -s * px + c * py])
      }
      return cloud
    })
  }

  it('puts the points of each class on its outline once the pose is undone', () => {
    const { data, truth } = generate(shapeClouds, { knobs: { n: 150, points: 24, classes: 5, noise: 0 }, key: key(1) })
    const y = toFlat(data.y)
    const onOutline: ((u: number, v: number) => number)[] = [
      (u, v) => Math.hypot(u, v) - 1,
      (u, v) => Math.max(Math.abs(u), Math.abs(v)) - 1,
      (u, v) =>
        Math.max(
          ...[270, 30, 150].map((deg) => Math.cos((deg * Math.PI) / 180) * u + Math.sin((deg * Math.PI) / 180) * v),
        ) - 0.5,
      (u, v) => Math.min(Math.abs(u), Math.abs(v)),
      (_u, v) => Math.abs(v),
    ]
    for (const [i, cloud] of canonical(data as never, truth).entries()) {
      for (const [u, v] of cloud as [number, number][]) {
        expect(
          Math.abs((onOutline[y[i] as number] as (u: number, v: number) => number)(u, v)),
          `class ${y[i]}`,
        ).toBeLessThan(1e-9)
      }
    }
  })

  it('has equal classes in no particular order, and the shapes named in the truth', () => {
    const { data, truth } = generate(shapeClouds, { knobs: { n: 90, classes: 3 }, key: key(2) })
    const y = toFlat(data.y)
    for (const c of [0, 1, 2]) expect(y.filter((v) => v === c)).toHaveLength(30)
    expect(y.slice(0, 30).some((v) => v !== y[0])).toBe(true)
    expect((truth.extra as { shapes: string[] }).shapes).toEqual(['circle', 'square', 'triangle'])
    expect(data.x.shape).toEqual([90, 64])
  })

  it('has no rotation when it is off, and jitter of the size asked for', () => {
    const still = generate(shapeClouds, { knobs: { n: 12, rotate: false }, key: key(3) })
    expect(toFlat((still.truth.latents ?? {})['angle'] as never).every((a) => a === 0)).toBe(true)
    const jittery = generate(shapeClouds, {
      knobs: { n: 300, points: 40, classes: 2, noise: 0.1, rotate: false },
      key: key(4),
    })
    const y = toFlat(jittery.data.y)
    const radii: number[] = []
    for (const [i, cloud] of canonical(jittery.data as never, jittery.truth).entries()) {
      if (y[i] === 0) for (const [u, v] of cloud as [number, number][]) radii.push(Math.hypot(u, v) - 1)
    }
    const sd = Math.sqrt(radii.reduce((t, r) => t + r * r, 0) / radii.length)
    expect(sd).toBeGreaterThan(0.07)
    expect(sd).toBeLessThan(0.16)
  })

  it('is learnable from a pose-free summary, and not from the raw coordinates', () => {
    const { data } = generate(shapeClouds, { knobs: { n: 600, points: 100, classes: 3, noise: 0.01 }, key: key(5) })
    const y = toFlat(data.y)
    const profile = rows(data.x).map((row) => {
      const pts: number[][] = []
      for (let j = 0; j < row.length; j += 2) pts.push([row[j] as number, row[j + 1] as number])
      const cx = pts.reduce((t, p) => t + (p[0] as number), 0) / pts.length
      const cy = pts.reduce((t, p) => t + (p[1] as number), 0) / pts.length
      const d = pts.map((p) => Math.hypot((p[0] as number) - cx, (p[1] as number) - cy))
      const mean = d.reduce((a, b) => a + b, 0) / d.length
      return d.map((v) => v / mean).sort((a, b) => a - b)
    })
    const centroidAccuracy = (features: number[][]): number => {
      const train = features.slice(0, 400)
      const test = features.slice(400)
      const centroids = [0, 1, 2].map((c) => {
        const members = train.filter((_, i) => y[i] === c)
        return (members[0] as number[]).map(
          (_, j) => members.reduce((t, m) => t + (m[j] as number), 0) / members.length,
        )
      })
      let correct = 0
      for (const [i, f] of test.entries()) {
        const dist = centroids.map((m) => f.reduce((t, v, j) => t + (v - (m[j] as number)) ** 2, 0))
        if (dist.indexOf(Math.min(...dist)) === y[400 + i]) correct++
      }
      return correct / test.length
    }
    expect(centroidAccuracy(profile)).toBeGreaterThan(0.9)
    expect(centroidAccuracy(rows(data.x))).toBeLessThan(0.6)
  })
})
