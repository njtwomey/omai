import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { nestedClusters } from './nested-clusters.ts'

const made = (seed: number, knobs: Record<string, number> = {}) =>
  generate(nestedClusters, { key: key(seed), knobs: { n: 240, groups: 8, dim: 5, ...knobs } })

const extraOf = (truth: { extra?: Readonly<Record<string, unknown>> }, name: string): unknown =>
  (truth.extra ?? {})[name]

describe('nestedClusters', () => {
  it('has the shapes asked and groups of near-equal size', () => {
    const { data, truth } = made(1)
    expect(data.x.shape).toEqual([240, 5])
    const counts = Array.from({ length: 8 }, (_, g) => toFlat(data.y).filter((v) => v === g).length)
    expect(Math.max(...counts) - Math.min(...counts)).toBeLessThanOrEqual(1)
    expect(toFlat(truth.clusters as Tensor)).toEqual(toFlat(data.y))
  })

  it('the merges are a linkage matrix whose last height is the root height', () => {
    const { truth } = made(2, { height: 7 })
    const rows = toArray(extraOf(truth, 'merges') as Tensor) as number[][]
    expect(rows.length).toBe(7)
    const heights = rows.map((r) => r[2] as number)
    expect(heights.every((h, i) => i === 0 || h >= (heights[i - 1] as number))).toBe(true)
    expect(heights[6]).toBeCloseTo(7, 10)
    expect(rows[6]?.[3]).toBe(8)
    // Every node but the last is merged exactly once.
    const children = rows.flatMap((r) => [r[0] as number, r[1] as number]).sort((a, b) => a - b)
    expect(children).toEqual(Array.from({ length: 14 }, (_, i) => i))
  })

  it('the cophenetic heights are the heights of the merges that first join two groups, and ultrametric', () => {
    const { truth } = made(3)
    const rows = toArray(extraOf(truth, 'merges') as Tensor) as number[][]
    const coph = toArray(extraOf(truth, 'cophenetic') as Tensor) as number[][]
    const leaves = new Map<number, number[]>(Array.from({ length: 8 }, (_, i) => [i, [i]]))
    rows.forEach(([a, b, h], i) => {
      for (const p of leaves.get(a as number) ?? [])
        for (const q of leaves.get(b as number) ?? []) {
          expect(coph[p as number]?.[q as number]).toBeCloseTo(h as number, 10)
          expect(coph[q]?.[p as number]).toBeCloseTo(h as number, 10)
        }
      leaves.set(8 + i, [...(leaves.get(a as number) ?? []), ...(leaves.get(b as number) ?? [])])
    })
    for (let i = 0; i < 8; i++) {
      expect(coph[i]?.[i]).toBe(0)
      for (let j = 0; j < 8; j++)
        for (let l = 0; l < 8; l++)
          expect(coph[i]?.[l] as number).toBeLessThanOrEqual(
            Math.max(coph[i]?.[j] as number, coph[j]?.[l] as number) + 1e-9,
          )
    }
  })

  it('squared distances between centres are 2 dim h on average, h the height of the merge', () => {
    // Many trees, so the average over the walks is close to its expectation.
    let sumRatio = 0
    let count = 0
    for (let seed = 0; seed < 60; seed++) {
      const { truth } = made(100 + seed, { groups: 6, dim: 20, height: 3 })
      const centres = toArray(extraOf(truth, 'centres') as Tensor) as number[][]
      const coph = toArray(extraOf(truth, 'cophenetic') as Tensor) as number[][]
      for (let i = 0; i < 6; i++)
        for (let j = i + 1; j < 6; j++) {
          const d2 = (centres[i] as number[]).reduce(
            (s, v, c) => s + (v - ((centres[j] as number[])[c] as number)) ** 2,
            0,
          )
          sumRatio += d2 / (2 * 20 * (coph[i]?.[j] as number))
          count++
        }
    }
    expect(sumRatio / count).toBeGreaterThan(0.9)
    expect(sumRatio / count).toBeLessThan(1.1)
  })

  it('cuts the tree at a height into the groups that have merged by then', () => {
    const { data, truth } = made(4, { height: 5 })
    const cut = extraOf(truth, 'labelsAt') as (h: number) => Tensor<'int32'>
    const rows = toArray(extraOf(truth, 'merges') as Tensor) as number[][]
    expect(toFlat(cut(0))).toEqual(toFlat(data.y))
    expect(new Set(toFlat(cut(5))).size).toBe(1)
    for (const [i, row] of rows.entries()) {
      const below = new Set(toFlat(cut((row[2] as number) - 1e-9))).size
      const at = new Set(toFlat(cut(row[2] as number))).size
      expect(below).toBe(8 - i)
      expect(at).toBe(7 - i)
    }
  })

  it('is the same for the same key, and a different tree for another', () => {
    const a = made(5).truth.extra?.['merges'] as Tensor
    expect(toFlat(made(5).truth.extra?.['merges'] as Tensor)).toEqual(toFlat(a))
    expect(toFlat(made(6).truth.extra?.['merges'] as Tensor)).not.toEqual(toFlat(a))
  })

  it('refuses fewer points than groups', () => {
    expect(() => made(7, { n: 4, groups: 8 })).toThrow(/cannot fill/)
  })
})
