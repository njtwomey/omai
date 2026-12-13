import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { key, keyFromPath, normal } from '../random/index.ts'
import { cov } from '../stats/index.ts'
import { add, mul, slice, tensor, toArray, toFlat } from '../tensor/index.ts'
import { metricSeries, runAlgorithm, stateFromJson, stateToJson } from '../trace/index.ts'
import {
  batchRanges,
  incrementalPca,
  incrementalPcaAlgorithm,
  pca,
  pcaSvdAlgorithm,
  powerPcaAlgorithm,
  sparsePca,
  sparsePcaAlgorithm,
} from './pca.ts'

const { data } = generate(blobs, { key: key(2), knobs: { n: 60, centers: 3, clusterStd: 1, nFeatures: 4 } })
const column = (
  t: ReturnType<typeof pca.fit>['transform'] extends (x: never) => infer R ? R : never,
  c: number,
): number[] => {
  const f = toFlat(t)
  const k = t.shape[1] ?? 1
  return f.filter((_, i) => i % k === c)
}

describe('PCA', () => {
  it('keeps min(n, d) components by default, as scikit-learn with n_components=None (B-5)', () => {
    const f = pca.fit(data)
    expect(f.params.components.length).toBe(4)
    expect(f.params.explainedVarianceRatio.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
    const wide = pca.fit({
      x: [
        [1, 2, 3],
        [2, 1, 0],
      ],
    })
    expect(wide.params.components.length).toBe(2)
    // Incremental PCA's default batch size (null: 5 d rows) fits as well.
    expect(incrementalPca.fit(data).params.components.length).toBe(2)
  })

  it('whitened scores have unit variance; the inverse transform of all components reconstructs', () => {
    const f = pca.with({ nComponents: 4, whiten: true }).fit(data)
    const z = f.transform(data.x)
    for (let c = 0; c < 4; c++) {
      const col = column(z, c)
      const mean = col.reduce((a, v) => a + v, 0) / col.length
      expect(col.reduce((a, v) => a + (v - mean) ** 2, 0) / (col.length - 1)).toBeCloseTo(1, 9)
    }
    const back = toFlat(f.inverseTransform(z))
    const x = toFlat(data.x)
    for (const [i, v] of back.entries()) expect(v).toBeCloseTo(x[i] ?? 0, 9)
  })

  it('power iteration finds the SVD components one per step, in order of variance', () => {
    const exact = pca.with({ nComponents: 3 }).fit(data)
    const power = pca.with({ nComponents: 3, solver: 'power' }).fit(data, { key: key(1), logs: 'all' })
    for (let c = 0; c < 3; c++) {
      expect(power.params.explainedVariance[c]).toBeCloseTo(exact.params.explainedVariance[c] ?? 0, 6)
      for (let j = 0; j < 4; j++)
        expect(power.params.components[c]?.[j]).toBeCloseTo(exact.params.components[c]?.[j] ?? 0, 5)
    }
    expect(metricSeries(power.run, 'solver/found').values).toEqual([0, 1, 2, 3])
    const s = pca.with({ nComponents: 3, solver: 'power' }).session(data, { key: key(1), logs: 'all' })
    s.advance({ steps: 1 })
    expect(s.fittedAt(1).params.components.length).toBe(1)
    expect(s.fittedAt(1).transform(data.x).shape).toEqual([60, 1])
  })

  it('the randomised solver agrees with the exact one on the leading components; states round-trip', () => {
    const exact = pca.with({ nComponents: 2 }).fit(data).params
    const rnd = pca.with({ nComponents: 2, solver: 'randomized' }).fit(data, { key: key(3) }).params
    expect(rnd.explainedVariance[0]).toBeCloseTo(exact.explainedVariance[0] ?? 0, 6)
    const state = runAlgorithm(pcaSvdAlgorithm(data.x, 2), { maxSteps: 1 }).state
    expect(stateFromJson(stateToJson(state))).toEqual(state)
    const p = runAlgorithm(powerPcaAlgorithm(data.x, 2), { maxSteps: 2, key: key(0) }).state
    expect(stateFromJson(stateToJson(p))).toEqual(p)
    expect(() => pcaSvdAlgorithm(data.x, 9)).toThrow()
  })

  it('incremental PCA matches PCA on the leading component and folds in one batch per step', () => {
    const exact = pca.with({ nComponents: 2 }).fit(data).params
    const inc = incrementalPca.with({ nComponents: 2, batchSize: 20 }).fit(data).params
    expect(inc.explainedVariance[0]).toBeCloseTo(exact.explainedVariance[0] ?? 0, 2)
    expect(batchRanges(10, 4)).toEqual([
      [0, 4],
      [4, 8],
      [8, 10],
    ])
    const state = runAlgorithm(
      incrementalPcaAlgorithm(data.x, 2, [
        [0, 30],
        [30, 60],
      ]),
      { maxSteps: 2 },
    ).state
    expect(state.seen).toBe(60)
    expect(stateFromJson(stateToJson(state))).toEqual(state)
  })

  it('sparse PCA with no penalty is the principal axis; with one it zeroes loadings', () => {
    const dense = pca.with({ nComponents: 1 }).fit(data).params.components[0] ?? []
    const none = sparsePca.with({ nComponents: 1, alpha: 0 }).fit(data, { key: key(2) }).params.components[0] ?? []
    for (const [j, v] of dense.entries()) expect(Math.abs(none[j] ?? 0)).toBeCloseTo(Math.abs(v), 4)
    const sparse = sparsePca.with({ nComponents: 2, alpha: 0.7 }).fit(data, { key: key(2) })
    expect(sparse.params.components.flat().filter((v) => v === 0).length).toBeGreaterThan(0)
    expect(sparse.transform(data.x).shape).toEqual([60, 2])
    const state = runAlgorithm(sparsePcaAlgorithm(data.x, 1, { alpha: 0.5 }), { maxSteps: 1, key: key(0) }).state
    expect(stateFromJson(stateToJson(state))).toEqual(state)
  })

  it('sparse PCA reports its components in order of explained variance', () => {
    for (const seed of [0, 1, 2, 3]) {
      const ev = sparsePca.with({ nComponents: 3, alpha: 0.8 }).fit(data, { key: key(seed) }).params.explainedVariance
      expect(ev).toEqual([...ev].sort((a, b) => b - a))
    }
  })

  it('sparse PCA puts the component of larger own variance first where the order found swaps them', () => {
    // Two graded factors: found first at this penalty is the component with less variance of its own.
    const z = normal(keyFromPath(0, 'graded-factors', 0, 1), [500, 2])
    const e = normal(keyFromPath(0, 'graded-factors', 0, 2), [500, 8])
    const a = tensor([1, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0])
    const b = tensor([0, 0, 0, 0.2, 0.4, 0.6, 0.8, 1])
    const signal = add(
      mul(mul(3, a), slice(z, [undefined, 0], [undefined, 1])),
      mul(mul(2, b), slice(z, [undefined, 1], [undefined, 2])),
    )
    const x = add(signal, mul(0.5, e))
    const s = toArray(cov(x, undefined, { rowvar: false, ddof: 0 })) as number[][]
    const own = (w: readonly number[]): number =>
      w.reduce((t, wi, i) => t + wi * (s[i] ?? []).reduce((u, sij, j) => u + sij * (w[j] ?? 0), 0), 0)
    const p = sparsePca.with({ nComponents: 2, alpha: 0.81 }).fit({ x }).params
    const [first, second] = p.components.map(own) as [number, number]
    expect(first).toBeGreaterThan(second)
    expect(p.explainedVariance[0]).toBeGreaterThan(p.explainedVariance[1] ?? 0)
    // The explained variance of the first is its own variance, with divisor n - 1.
    expect(p.explainedVariance[0]).toBeCloseTo((first * 500) / 499, 9)
  })
})
