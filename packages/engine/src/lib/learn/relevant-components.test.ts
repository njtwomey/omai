import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  arange,
  matmul,
  mod,
  mul,
  reshape,
  sliceAxis,
  type Tensor,
  tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { kNeighboursClassifier } from './neighbours.ts'
import { relevantComponentAnalysis } from './relevant-components.ts'

const code = (f: () => unknown): string | undefined => {
  try {
    f()
  } catch (e) {
    return e instanceof OmaiError ? e.code : 'other'
  }
  return undefined
}

/** Two chunklets of four rows, each spread by 1 along the first feature and 0.5 along the second. */
const x = [
  [0, 0],
  [2, 0],
  [0, 1],
  [2, 1],
  [10, 5],
  [12, 5],
  [10, 6],
  [12, 6],
]
const y = [0, 0, 0, 0, 1, 1, 1, 1]

/** The covariance of the rows about the mean of their own chunklet, for the rows with a label of 0 or more. */
function withinOf(rows: readonly (readonly number[])[], labels: readonly number[]): number[][] {
  const d = rows[0]?.length ?? 0
  const centred = rows.map((r) => [...r])
  for (const c of new Set(labels.filter((l) => l >= 0))) {
    const members = labels.flatMap((l, i) => (l === c ? [i] : []))
    const centre = Array.from(
      { length: d },
      (_, j) => members.reduce((a, i) => a + (rows[i]?.[j] ?? 0), 0) / members.length,
    )
    for (const i of members) centred[i] = (rows[i] ?? []).map((v, j) => v - (centre[j] ?? 0))
  }
  const kept = labels.flatMap((l, i) => (l >= 0 ? [centred[i] ?? []] : []))
  return Array.from({ length: d }, (_, a) =>
    Array.from({ length: d }, (_, b) => kept.reduce((s, r) => s + (r[a] ?? 0) * (r[b] ?? 0), 0) / kept.length),
  )
}

describe('relevantComponentAnalysis', () => {
  it('whitens a hand-worked example: the within-chunklet covariance is diag(1, 0.25), so the map is diag(1, 2)', () => {
    const f = relevantComponentAnalysis().fit({ x, y })
    expect(f.params.withinCovariance[0]?.[0]).toBeCloseTo(1, 12)
    expect(f.params.withinCovariance[1]?.[1]).toBeCloseTo(0.25, 12)
    expect(f.params.withinCovariance[0]?.[1]).toBeCloseTo(0, 12)
    expect(f.params.components[0]?.[0]).toBeCloseTo(1, 12)
    expect(f.params.components[1]?.[1]).toBeCloseTo(2, 12)
    expect(f.params.components[0]?.[1]).toBeCloseTo(0, 12)
    expect(f.params.eigenvalues[0]).toBeCloseTo(1, 12)
    expect(f.params.eigenvalues[1]).toBeCloseTo(0.25, 12)
    expect(f.params.chunklets).toBe(2)
    expect(f.params.points).toBe(8)
    const out = toFlat(f.transform([[2, 1]]))
    expect(out[0]).toBeCloseTo(2, 12)
    expect(out[1]).toBeCloseTo(2, 12)
  })

  it('leaves the identity as the covariance within chunklets after the map, for a planted noise matrix', () => {
    const planted = tensor([
      [2, 0.5, 0],
      [0, 1, 0.3],
      [0, 0, 0.2],
    ])
    const labels = toFlat(mod(arange(60), 6))
    const centres = toArray(mul(normal(key(4), [6, 3]), 5)) as number[][]
    const noise = toArray(matmul(normal(key(3), [60, 3]), planted)) as number[][]
    const rows = noise.map((r, i) => r.map((v, j) => v + (centres[labels[i] ?? 0]?.[j] ?? 0)))
    const f = relevantComponentAnalysis().fit({ x: rows, y: [...labels] })
    const after = toArray(f.transform(rows)) as number[][]
    withinOf(after, [...labels]).forEach((row, i) => {
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(i === j ? 1 : 0, 9)
      })
    })
  })

  it('ignores rows with a label below 0, and a chunklet of one row counts only in the number of rows', () => {
    const base = relevantComponentAnalysis().fit({ x, y })
    const loose = relevantComponentAnalysis().fit({ x: [...x, [100, -50], [-30, 8]], y: [...y, -1, -4] })
    expect(loose.params.components).toEqual(base.params.components)
    expect(loose.params.points).toBe(8)
    const single = relevantComponentAnalysis().fit({ x: [...x, [100, -50]], y: [...y, 7] })
    expect(single.params.chunklets).toBe(3)
    expect(single.params.points).toBe(9)
    expect(single.params.withinCovariance[0]?.[0]).toBeCloseTo(8 / 9, 12)
  })

  it('makes nearest-neighbour classification see the class, not a nuisance with the larger variance', () => {
    const z = normal(key(8), [140, 2])
    const label = mod(arange(140), 2)
    const features = add(mul(z, tensor([1000, 0.3])), matmul(reshape(label, [140, 1]), tensor([[0, 2]]))) as Tensor
    const labels = toFlat(label)
    const accuracy = (map: (rows: Tensor) => Tensor): number => {
      const rows = map(features)
      const model = kNeighboursClassifier({ nNeighbors: 1 }).fit({
        x: sliceAxis(rows, 0, 0, 100),
        y: labels.slice(0, 100),
      })
      const guess = toFlat(model.predict(sliceAxis(rows, 0, 100, 140)))
      return guess.filter((g, i) => g === labels[100 + i]).length / 40
    }
    const fitted = relevantComponentAnalysis().fit({ x: sliceAxis(features, 0, 0, 100), y: labels.slice(0, 100) })
    expect(accuracy((rows) => rows)).toBeLessThan(0.8)
    expect(accuracy((rows) => fitted.transform(rows))).toBeGreaterThanOrEqual(0.95)
  })

  it('keeps the direction the chunklets are tightest along when asked for fewer components', () => {
    const z = normal(key(9), [60, 2])
    const label = mod(arange(60), 2)
    const rows = add(mul(z, tensor([5, 0.5])), matmul(reshape(label, [60, 1]), tensor([[0, 6]]))) as Tensor
    const f = relevantComponentAnalysis({ nComponents: 1 }).fit({ x: rows, y: [...toFlat(label)] })
    const [a = 0, b = 0] = f.params.components[0] ?? []
    expect(f.params.components).toHaveLength(1)
    expect(Math.abs(a)).toBeLessThan(0.1 * Math.abs(b))
    expect(toArray(f.transform(rows)) as number[][]).toHaveLength(60)
    expect((toArray(f.transform(rows)) as number[][])[0]).toHaveLength(1)
  })

  it('whitens the variance within chunklets along the kept directions to one, plus epsilon when given', () => {
    const z = normal(key(10), [90, 4])
    const label = toFlat(mod(arange(90), 6))
    const rows = toArray(mul(z, tensor([3, 2, 1, 0.5]))) as number[][]
    const f = relevantComponentAnalysis({ nComponents: 2 }).fit({ x: rows, y: [...label] })
    const after = toArray(f.transform(rows)) as number[][]
    withinOf(after, [...label]).forEach((row, i) => {
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(i === j ? 1 : 0, 9)
      })
    })
  })

  it('needs an epsilon when the chunklets leave a direction without spread, and refuses to invert it otherwise', () => {
    const rows = toArray(normal(key(11), [6, 5])) as number[][]
    const labels = [0, 0, 0, 1, 1, 1]
    expect(code(() => relevantComponentAnalysis().fit({ x: rows, y: labels }))).toBe('value')
    const f = relevantComponentAnalysis({ epsilon: 0.1 }).fit({ x: rows, y: labels })
    expect(f.params.components.flat().every(Number.isFinite)).toBe(true)
    // The ridge is added to the covariance: the map whitens C + 0.1 I, so C is mapped to something below the identity.
    const after = withinOf(toArray(f.transform(rows)) as number[][], labels)
    expect(after[0]?.[0] ?? 2).toBeLessThan(1)
  })

  it('refuses missing labels, sample weights, no chunklet of two rows, and bad hyperparameters', () => {
    expect(code(() => relevantComponentAnalysis().fit({ x }))).toBe('value')
    expect(code(() => relevantComponentAnalysis().fit({ x, y, weights: y.map(() => 1) }))).toBe('value')
    expect(code(() => relevantComponentAnalysis().fit({ x, y: [0, 1, 2, 3, 4, 5, 6, 7] }))).toBe('value')
    expect(code(() => relevantComponentAnalysis().fit({ x, y: [0, 0, 0, 0, 1, 1, 1] }))).toBe('shape')
    expect(code(() => relevantComponentAnalysis({ nComponents: 0 }).fit({ x, y }))).toBe('value')
    expect(code(() => relevantComponentAnalysis({ nComponents: 3 }).fit({ x, y }))).toBe('value')
    expect(code(() => relevantComponentAnalysis({ epsilon: -1 }).fit({ x, y }))).toBe('value')
  })

  it('reports the chunklet sizes, the covariance, its eigenvalues and the map; and revives from its parameters', () => {
    const f = relevantComponentAnalysis().withObservables({ fit: 'all' }).fit({ x, y })
    expect(toFlat(f.observed['solver/chunkletSizes'])).toEqual([4, 4])
    expect(f.observed['solver/withinCovariance'].shape).toEqual([2, 2])
    const eigenvalues = toFlat(f.observed['solver/eigenvalues'])
    expect(eigenvalues[0]).toBeCloseTo(1, 12)
    expect(eigenvalues[1]).toBeCloseTo(0.25, 12)
    expect(toArray(f.observed['solver/transform'])).toEqual(f.params.components)
    const again = relevantComponentAnalysis().revive(JSON.parse(JSON.stringify(f.params)))
    expect(toFlat(again.transform([[3, 3]]))).toEqual(toFlat(f.transform([[3, 3]])))
  })
})
