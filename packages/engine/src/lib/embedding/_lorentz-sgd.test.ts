/**
 * The Lorentz embedding step on plain buffers against the same step by automatic differentiation: the loss of a batch
 * and the table after several steps, for two curvatures and a batch that repeats a node, and the hyperboloid constraint.
 */

import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { lorentzDistance, lorentzInner, poincareToLorentz } from '../numerics/geometry/index.ts'
import { riemannianManifold } from '../optim/index.ts'
import { key, uniform } from '../random/index.ts'
import { expandDims, fromStorage, item, mul, neg, reshape, take, toFlat, type Value, zeros } from '../tensor/index.ts'
import { lorentzSgd } from './_lorentz-sgd.ts'

const n = 9
const d = 3

/** The step of `poincareEmbedding` on the hyperboloid as it was written with tensors. */
function reference(
  table: Value,
  first: readonly number[],
  candidates: readonly number[],
  k: number,
  rate: number,
  curvature: number,
): { loss: number; table: Value } {
  const size = first.length
  const firstIndex = fromStorage(Int32Array.from(first), [size], 'int32')
  const candidateIndex = fromStorage(Int32Array.from(candidates), [size * (1 + k)], 'int32')
  const lossOf = (z: Value): Value => {
    const a = expandDims(take(z, firstIndex, 0), 1)
    const c = reshape(take(z, candidateIndex, 0), [size, 1 + k, -1])
    const logits = neg(lorentzDistance(a, c, { curvature }))
    return mul(crossEntropy(logits, zeros([size], { dtype: 'int32' })), size)
  }
  const { value, grad } = valueAndGrad(lossOf)(table)
  const manifold = riemannianManifold({ manifold: 'lorentz', curvature })
  return { loss: item(value), table: manifold.retract(table, mul(manifold.gradient(table, grad), -rate)) }
}

describe('lorentzSgd', () => {
  const start = (curvature: number): Float64Array => {
    const raw = uniform(key(6), [n, d], { low: -1, high: 1 })
    const scale = [0.05, 0.3, 0.6, 0.9, 0.7, 0.2, 0.8, 0.5, 0.4]
    const ball = mul(raw, reshape(fromStorage(Float64Array.from(scale), [n], 'float64'), [n, 1]))
    return Float64Array.from(toFlat(poincareToLorentz(mul(ball, 1 / Math.sqrt(curvature * d)), { curvature })))
  }
  const first = [0, 4, 4, 7]
  const k = 3
  const candidates = [1, 2, 5, 8, 3, 0, 6, 1, 5, 2, 7, 0, 8, 1, 6, 3]

  it.each([1, 0.5])('takes the same loss and the same step as the tensor form at curvature %f', (curvature) => {
    const sgd = lorentzSgd(start(curvature), n, d + 1, curvature)
    let table: Value = fromStorage(Float64Array.from(sgd.table), [n, d + 1], 'float64')
    for (let step = 0; step < 5; step++) {
      const expected = reference(table, first, candidates, k, 0.05, curvature)
      const loss = sgd.step(first, candidates, k, 0.05)
      expect(loss).toBeCloseTo(expected.loss, 10)
      table = expected.table
      const want = toFlat(table)
      for (const [i, v] of sgd.table.entries()) expect(v).toBeCloseTo(want[i] as number, 10)
    }
  })

  it('stays on the hyperboloid and leaves the points it did not touch where they were', () => {
    const sgd = lorentzSgd(start(1), n, d + 1, 1)
    const before = Float64Array.from(sgd.table)
    sgd.step([0], [1, 2, 3, 4], 3, 2)
    for (const node of [5, 6, 7, 8])
      for (let i = 0; i <= d; i++) expect(sgd.table[node * (d + 1) + i]).toBe(before[node * (d + 1) + i])
    for (let node = 0; node < n; node++) {
      const row = Array.from(sgd.table.slice(node * (d + 1), (node + 1) * (d + 1)))
      expect(item(lorentzInner(row, row))).toBeCloseTo(-1, 9)
    }
  })
})
