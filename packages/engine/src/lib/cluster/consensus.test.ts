import { describe, expect, it } from 'vitest'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, mod, mul, stack, toArray, toFlat } from '../tensor/index.ts'
import { recorder } from '../trace/index.ts'
import { coAssociation, consensusClustering, consensusSweep } from './consensus.ts'

const N = 60
const truth = mod(arange(N), 3)
// Three blobs at the corners of a triangle.
const centres = stack([mul(truth, 6), mul(mod(add(truth, 1), 2), 8)], 1)
const x = add(centres, mul(normal(key(2), [N, 2]), 0.7))

describe('consensusClustering', () => {
  it.each(['kmeans', 'average', 'pam'] as const)('%s finds the three blobs without doubt', (base) => {
    const model = consensusClustering.with({ nClusters: 3, base, runs: 30 }).fit({ x }, { key: key(1) })
    expect(adjustedRandScore(truth, model.params.labels).estimate.value).toBe(1)
    expect(model.params.ambiguity).toBeLessThan(0.05)
    for (const c of model.params.clusterConsensus) expect(c).toBeGreaterThan(0.95)
    expect([...model.params.order].sort((a, b) => a - b)).toEqual(toFlat(arange(N)))
    expect(toFlat(model.predict(x))).toEqual(model.params.labels)
  })

  it('records each run, and the matrix is the count of the recorded labels', () => {
    const model = consensusClustering
      .with({ nClusters: 2, runs: 12 })
      .withObservables({ fit: { 'solver/labels': true, 'solver/consensus': true, 'solver/ambiguity': true } })
      .fit({ x }, { key: key(5) })
    const runs = model.observed['solver/labels'].values.map((v) => toFlat(v))
    expect(runs).toHaveLength(12)
    const [i, j] = [0, 3]
    const drawn = runs.filter((r) => r[i] !== -1 && r[j] !== -1)
    const together = drawn.filter((r) => r[i] === r[j])
    expect(model.params.consensus[i]?.[j]).toBeCloseTo(together.length / drawn.length, 12)
    expect(toArray(model.observed['solver/consensus'].values.at(-1) as never)).toEqual(model.params.consensus)
    expect(toFlat(model.observed['solver/ambiguity'].values).at(-1)).toBeCloseTo(model.params.ambiguity, 12)
  })

  it('is symmetric with ones on the diagonal', () => {
    const m = coAssociation(x, { nClusters: 4, runs: 15, key: key(7) })
    for (let i = 0; i < N; i++) {
      expect(m[i]?.[i]).toBe(1)
      for (let j = 0; j < N; j++) expect(m[i]?.[j]).toBe(m[j]?.[i])
    }
  })

  it('takes a function as the base clusterer', () => {
    // Split at the first coordinate's two thresholds: the same answer in every run.
    const cut = (rows: Parameters<typeof toArray>[0]) =>
      (toArray(rows) as number[][]).map((r) => ((r[0] as number) < 3 ? 0 : (r[0] as number) < 9 ? 1 : 2))
    const m = coAssociation(x, { nClusters: 3, runs: 5, base: cut })
    expect(new Set(m.flat())).toEqual(new Set([0, 1]))
  })

  it('chooses the number of blobs, and records a point per k', () => {
    const tape = recorder()
    const sweep = consensusSweep(x, [2, 3, 4, 5], key(3), { runs: 30, tracer: tape })
    expect(sweep.best).toBe(3)
    expect(sweep.cdf[1]?.at(-1)).toBe(1)
    expect(sweep.delta).toHaveLength(4)
    const points = tape.run().events.flatMap((e) => (e.type === 'metric' && e.name === 'ambiguity' ? [e.value] : []))
    expect(points).toEqual(sweep.ambiguity)
  })

  it('refuses more clusters than a subsample holds', () => {
    expect(() => coAssociation([[0], [1], [2]], { nClusters: 3, fraction: 0.5 })).toThrow(/nClusters/)
  })
})
