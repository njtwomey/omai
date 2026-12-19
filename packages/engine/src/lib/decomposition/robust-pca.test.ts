import { describe, expect, it } from 'vitest'
import { linalg } from '../numerics/index.ts'
import { key, normal, split, uniform } from '../random/index.ts'
import {
  abs,
  add,
  argmax,
  greater,
  item,
  matmul,
  mul,
  norm,
  notEqual,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import { metricSeries, runAlgorithm, stateFromJson, stateToJson } from '../trace/index.ts'
import { robustPca, robustPcaAlgorithm } from './robust-pca.ts'

/** A rank-2 matrix of 30 x 20 with about 5% of its entries replaced by large spikes, and the parts it is made of. */
function planted(): { m: Tensor; low: Tensor; sparse: Tensor; support: Tensor } {
  const [k1, k2, k3, k4] = split(key(1), 4) as [
    ReturnType<typeof key>,
    ReturnType<typeof key>,
    ReturnType<typeof key>,
    ReturnType<typeof key>,
  ]
  const low = matmul(normal(k1, [30, 2]), normal(k2, [2, 20])) as Tensor
  const support = greater(uniform(k3, [30, 20]), 0.95) as Tensor
  const sparse = where(support, mul(normal(k4, [30, 20]), 10), 0) as Tensor
  return { m: add(low, sparse) as Tensor, low, sparse, support }
}

const relative = (a: TensorLike, b: TensorLike): number => item(norm(sub(a, b))) / item(norm(b))

describe('principal component pursuit', () => {
  const { m, low, sparse, support } = planted()

  it('recovers the planted low-rank and sparse parts with either solver', () => {
    for (const solver of ['alm', 'admm'] as const) {
      const run = runAlgorithm(robustPcaAlgorithm(m, { solver }), { maxSteps: 300 })
      expect(run.status).toBe('converged')
      expect(run.steps).toBeLessThan(100)
      expect(run.state.rank).toBe(2)
      expect(relative(run.state.low, low)).toBeLessThan(1e-5)
      expect(relative(run.state.sparse, sparse)).toBeLessThan(1e-5)
      // The support of the sparse part is exactly the planted one: no spike missed and no entry invented.
      expect(item(sum(notEqual(notEqual(run.state.sparse, 0), support)))).toBe(0)
      expect(relative(add(run.state.low, run.state.sparse) as Tensor, m)).toBeLessThan(1e-6)
    }
  })

  it('does what ordinary PCA cannot: a rank-2 truncation of the contaminated matrix keeps the spikes', () => {
    const { u, s, vh } = linalg.svd(m)
    const columns = (a: Tensor): Tensor => sliceAxis(a, 1, 0, 2) as Tensor
    const truncated = matmul(
      mul(columns(u as Tensor), sliceAxis(s as Tensor, 0, 0, 2)),
      sliceAxis(vh as Tensor, 0, 0, 2),
    ) as Tensor
    expect(relative(truncated, low)).toBeGreaterThan(0.3)
    expect(relative(robustPca().fit({ x: m }).params.low, low)).toBeLessThan(1e-5)
  })

  it('moves between its two limits with lambda: a huge weight keeps all of M in L, a tiny one all of it in S', () => {
    const heavy = runAlgorithm(robustPcaAlgorithm(m, { lambda: 1e3 }), { maxSteps: 300 }).state
    expect(heavy.nonzero).toBe(0)
    expect(heavy.rank).toBe(linalg.matrixRank(m))
    expect(relative(heavy.low, m)).toBeLessThan(1e-6)
    const light = runAlgorithm(robustPcaAlgorithm(m, { lambda: 1e-3 }), { maxSteps: 300 }).state
    expect(light.rank).toBe(0)
    expect(light.nonzero).toBe(1)
    expect(relative(light.sparse, m)).toBeLessThan(1e-6)
  })

  it('records its objective, rank and sparsity per step, and its state round-trips through JSON', () => {
    const alg = robustPcaAlgorithm(m)
    const fitted = robustPca().fit({ x: m }, { key: key(0), logs: 'all' })
    const ranks = metricSeries(fitted.run, 'solver/rank').values
    expect(ranks.at(-1)).toBe(2)
    expect(metricSeries(fitted.run, 'solver/residual').values.at(-1) as number).toBeLessThan(1e-7)
    const state = runAlgorithm(alg, { maxSteps: 5 }).state
    const back = stateFromJson(JSON.parse(JSON.stringify(stateToJson(state)))) as typeof state
    expect(toArray(back.low)).toEqual(toArray(state.low))
    expect(back.mu).toBe(state.mu)
  })

  it('the estimator gives the parts, the row space and verbs for new rows', () => {
    const fitted = robustPca().fit({ x: m })
    expect(fitted.params.converged).toBe(true)
    expect(fitted.params.rank).toBe(2)
    expect(fitted.params.components.length).toBe(2)
    expect(fitted.params.lambda).toBeCloseTo(1 / Math.sqrt(30), 14)
    // A row of the low-rank part lies in the row space, so it projects onto itself with nothing left over.
    const row = (toArray(low) as number[][]).slice(3, 4)
    expect(Math.max(...toFlat(abs(sub(fitted.lowRank(row), row))))).toBeLessThan(1e-5)
    expect(Math.max(...toFlat(abs(fitted.sparsePart(row))))).toBeLessThan(1e-5)
    // The same row with one spike: the largest entry beyond the row space is the spike.
    const spiked = [(row[0] as number[]).map((v, j) => (j === 7 ? v + 25 : v))]
    expect(item(argmax(abs(fitted.sparsePart(spiked))))).toBe(7)
    expect(fitted.transform(row).shape).toEqual([1, 2])
    expect(toFlat(fitted.inverseTransform(fitted.transform(row)))).toEqual(toFlat(fitted.lowRank(row)))
    const revived = robustPca().revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.transform(row))).toEqual(toFlat(fitted.transform(row)))
  })

  it('does not stop at a feasible point that is not the minimiser', () => {
    // One large entry in a matrix of ones: L all ones and S = 6 there, at objective 3 + 6 / sqrt(3).
    const spike = [
      [1, 1, 7],
      [1, 1, 1],
      [1, 1, 1],
    ]
    for (const solver of ['alm', 'admm'] as const) {
      const run = runAlgorithm(robustPcaAlgorithm(spike, { solver }), { maxSteps: 2000 })
      expect(run.status).toBe('converged')
      expect(run.state.objective).toBeCloseTo(3 + 6 / Math.sqrt(3), 4)
      expect((toArray(run.state.sparse) as number[][])[0]?.[2]).toBeCloseTo(6, 4)
    }
  })

  it('balancing the residuals of the fixed penalty takes fewer steps to the same parts', () => {
    const fixed = runAlgorithm(robustPcaAlgorithm(m, { solver: 'admm', mu: 1e-3 }), { maxSteps: 3000 })
    const balanced = runAlgorithm(robustPcaAlgorithm(m, { solver: 'admm', mu: 1e-3, adaptiveRho: true }), {
      maxSteps: 3000,
    })
    expect(balanced.status).toBe('converged')
    expect(balanced.steps).toBeLessThan(fixed.steps)
    expect(relative(balanced.state.low, low)).toBeLessThan(1e-4)
  })

  it('handles the zero matrix, and refuses a weight or tolerance that is not positive', () => {
    const run = runAlgorithm(robustPcaAlgorithm(zeros([4, 3])), { maxSteps: 5 })
    expect(run.status).toBe('converged')
    expect(run.state.rank).toBe(0)
    expect(() => robustPcaAlgorithm(m, { lambda: 0 })).toThrow(/lambda/)
    expect(() => robustPcaAlgorithm(m, { tol: -1 })).toThrow(/tol/)
  })
})
