/**
 * The Poincare embedding step on plain buffers against the same step by automatic differentiation: the loss of a batch
 * and the table after one step (and after several), for two curvatures, a batch that repeats a node and points near the
 * boundary.
 */

import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { poincareDistance } from '../numerics/geometry/index.ts'
import { riemannianManifold } from '../optim/index.ts'
import { key, uniform } from '../random/index.ts'
import { expandDims, fromStorage, item, mul, neg, reshape, take, toFlat, type Value, zeros } from '../tensor/index.ts'
import { poincareSgd } from './_poincare-sgd.ts'

const n = 9
const d = 3

/** The step of `poincareEmbedding` as it was written with tensors: the loss's gradient, the metric, the retraction. */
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
    const logits = neg(poincareDistance(a, c, { curvature }))
    return mul(crossEntropy(logits, zeros([size], { dtype: 'int32' })), size)
  }
  const { value, grad } = valueAndGrad(lossOf)(table)
  const manifold = riemannianManifold({ manifold: 'poincare', curvature })
  return { loss: item(value), table: manifold.retract(table, mul(manifold.gradient(table, grad), -rate)) }
}

describe('poincareSgd', () => {
  // Points over a range of radii, some close to the boundary of the ball of curvature 1.
  const start = (curvature: number): Float64Array => {
    const raw = toFlat(uniform(key(5), [n * d], { low: -1, high: 1 }))
    const scale = [0.05, 0.3, 0.6, 0.9, 0.98, 0.2, 0.7, 0.95, 0.5]
    return Float64Array.from(raw, (v, i) => {
      const row = Math.floor(i / d)
      return (v * (scale[row] ?? 0.5)) / Math.sqrt(curvature) / Math.sqrt(d)
    })
  }
  const first = [0, 4, 4, 7]
  const k = 3
  // Positives then negatives of each pair; the second and third pairs share a first node and some negatives.
  const candidates = [1, 2, 5, 8, 3, 0, 6, 1, 5, 2, 7, 0, 8, 1, 6, 3]

  it.each([1, 0.5])('takes the same loss and the same step as the tensor form at curvature %f', (curvature) => {
    const sgd = poincareSgd(start(curvature), n, d, curvature, 1e-5)
    let table: Value = fromStorage(Float64Array.from(sgd.table), [n, d], 'float64')
    for (let step = 0; step < 5; step++) {
      const expected = reference(table, first, candidates, k, 0.05, curvature)
      const loss = sgd.step(first, candidates, k, 0.05)
      expect(loss).toBeCloseTo(expected.loss, 10)
      table = expected.table
      const want = toFlat(table)
      for (const [i, v] of sgd.table.entries()) expect(v).toBeCloseTo(want[i] as number, 11)
    }
  })

  it('leaves the points it did not touch where they were, and keeps every point inside the ball', () => {
    const sgd = poincareSgd(start(1), n, d, 1, 1e-5)
    const before = Float64Array.from(sgd.table)
    sgd.step([0], [1, 2, 3, 4], 3, 5)
    for (const node of [5, 6, 7, 8])
      for (let i = 0; i < d; i++) expect(sgd.table[node * d + i]).toBe(before[node * d + i])
    for (let node = 0; node < n; node++) {
      expect(Math.hypot(...Array.from(sgd.table.slice(node * d, node * d + d)))).toBeLessThanOrEqual(1 - 1e-5 + 1e-12)
    }
  })
})
