import { describe, expect, it } from 'vitest'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, matmul, mod, mul, oneHot, sum, type Tensor, tanh, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { deepEmbeddedClustering, deepEmbeddedClusteringAlgorithm, studentTAssignments } from './deep.ts'

// Three groups in two hidden dimensions, seen through a fixed nonlinear map into eight columns with a little noise.
const n = 90
const truth = mod(arange(0, n, 1, { dtype: 'int32' }), 3)
const centres = [
  [2, 0],
  [-1, 1.7],
  [-1, -1.7],
]
const hidden = add(matmul(oneHot(truth, 3), centres), mul(normal(key(1), [n, 2]), 0.35))
const x = add(tanh(matmul(hidden, normal(key(2), [2, 8]))), mul(normal(key(3), [n, 8]), 0.05)) as Tensor
const rows = toArray(x) as number[][]
const labels = toFlat(truth as Tensor)
const agreement = (found: readonly number[]): number => adjustedRandScore(labels, found).estimate.value
const options = { nClusters: 3, encoder: [16, 2], pretrain: 200, steps: 100 }

describe('deep embedded clustering', () => {
  it('finds the groups behind a nonlinear view and tightens them', () => {
    const run = runAlgorithm(deepEmbeddedClusteringAlgorithm(rows, options), {
      maxSteps: 301,
      key: key(4),
    })
    expect(['converged', 'completed']).toContain(run.status)
    expect(agreement(toFlat(run.state.labels as Tensor))).toBeGreaterThan(0.95)
    // The share of each row's mass on its cluster grows from the start of clustering to the end.
    const sharpness = (q: Tensor): number => toFlat(sum(mul(q, q)))[0] as number
    const at = runAlgorithm(deepEmbeddedClusteringAlgorithm(rows, options), { maxSteps: 200, key: key(4) })
    expect(at.state.phase).toBe('cluster')
    expect(sharpness(run.state.assignments as Tensor)).toBeGreaterThan(sharpness(at.state.assignments as Tensor))
  })

  it('rebuilds the rows better with the decoder kept while clustering than without it', () => {
    const at = (gamma: number) =>
      runAlgorithm(deepEmbeddedClusteringAlgorithm(rows, { ...options, gamma, tol: 0 }), {
        maxSteps: 301,
        key: key(4),
      }).state
    expect(at(10).reconstruction).toBeLessThan(at(0).reconstruction)
  })

  it('assigns new rows through the codes, as the fit did the old ones', () => {
    const fitted = deepEmbeddedClustering.with({ ...options }).fit({ x: rows })
    expect(toFlat(fitted.predict(rows))).toEqual(fitted.params.labels)
    expect(fitted.transform(rows).shape).toEqual([n, 2])
    const p = fitted.predictProba(rows)
    expect(p.shape).toEqual([n, 3])
    for (const total of toFlat(sum(p, 1) as Tensor)) expect(total).toBeCloseTo(1, 12)
    expect(toFlat(p)).toEqual(toFlat(studentTAssignments(fitted.transform(rows), fitted.params.centres)))
  })

  it('refuses a negative weight and more clusters than rows', () => {
    expect(() => deepEmbeddedClusteringAlgorithm(rows, { nClusters: 3, gamma: -1 })).toThrow(/gamma/)
    expect(() => deepEmbeddedClusteringAlgorithm(rows, { nClusters: 91 })).toThrow(/nClusters/)
  })
})
