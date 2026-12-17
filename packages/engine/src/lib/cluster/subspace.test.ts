import { describe, expect, it } from 'vitest'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, concat, matmul, mul, reshape, take, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { kMeans } from './kmeans.ts'
import { sparseSubspaceAlgorithm, sparseSubspaceClustering } from './subspace.ts'

// Thirty points on each of three lines through the origin of 3-D, with a little noise.
const along = add(mul(arange(30), 0.1), -1.45)
const line = (direction: number[]) => matmul(reshape(along, [30, 1]), reshape(direction, [1, 3]))
const x = add(concat([line([1, 1, 0]), line([-1, 1, 1]), line([0, -1, 2])], 0), mul(normal(key(5), [90, 3]), 0.01))
const truth = Array.from({ length: 90 }, (_, i) => Math.floor(i / 30))

describe('sparseSubspaceClustering', () => {
  it('finds the lines that k-means cannot', () => {
    const f = sparseSubspaceClustering.with({ nClusters: 3 }).fit({ x })
    expect(adjustedRandScore(truth, f.params.labels).estimate.value).toBeGreaterThan(0.9)
    const k = kMeans.with({ nClusters: 3, nInit: 5 }).fit({ x })
    expect(adjustedRandScore(truth, k.params.labels).estimate.value).toBeLessThan(0.3)
    for (const [i, row] of f.params.coefficients.entries()) expect(row[i]).toBe(0)
  })

  it('writes each row from the others, and sums to one when affine', () => {
    const few = take(x, arange(0, 90, 3), 0)
    const run = runAlgorithm(sparseSubspaceAlgorithm(few, { affine: true, tol: 1e-4 }), { maxSteps: 5000 })
    expect(run.status).toBe('converged')
    for (let j = 0; j < 30; j++) {
      let total = 0
      for (let i = 0; i < 30; i++) total += run.state.c[i * 30 + j] as number
      expect(total).toBeCloseTo(1, 3)
    }
  })

  it('records the coefficients becoming sparse as the objective falls', () => {
    const f = sparseSubspaceClustering
      .with({ nClusters: 3, maxIter: 100 })
      .withObservables({ fit: { 'solver/nonzeros': true, 'solver/coefficients': true, 'solver/objective': true } })
      .fit({ x })
    const nonzeros = toFlat(f.observed['solver/nonzeros'].values)
    expect(nonzeros[0]).toBe(0)
    expect(nonzeros.at(-1) as number).toBeLessThan(Math.max(...nonzeros))
    const objective = toFlat(f.observed['solver/objective'].values)
    expect(objective.at(-1) as number).toBeLessThan((objective[0] as number) / 5)
    expect(f.observed['solver/coefficients'].values.at(-1)?.shape).toEqual([90, 90])
  })

  it('labels a new row by its nearest training row', () => {
    const f = sparseSubspaceClustering.with({ nClusters: 3 }).fit({ x })
    expect(toFlat(f.predict([[1.45, 1.45, 0]]))).toEqual([f.params.labels[29]])
  })

  it('refuses a row orthogonal to all the others without a given lambda', () => {
    expect(() =>
      sparseSubspaceAlgorithm([
        [1, 0],
        [0, 1],
        [0, 2],
      ]),
    ).toThrow(/orthogonal/)
  })
})
