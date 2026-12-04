import { describe, expect, it } from 'vitest'
import { dgemv } from '../../numerics/linalg/index.ts'
import { euclideanMetric } from './integrators.ts'

const dense = [2, 0.5, 0, 0.5, 1, 0.25, 0, 0.25, 3]
const diagonal = [2, 0.5, 4]
const p = [1, -2, 0.5]
const q = [0.25, 3, -1]

describe('euclideanMetric velocity buffers', () => {
  it.each([
    ['dense', dense],
    ['diagonal', diagonal],
  ])('%s: velocity into a given array is the same product, the array itself', (_, imm) => {
    const metric = euclideanMetric(imm, 3)
    const out = new Float64Array(3).fill(9)
    const v = metric.velocity(p, out)
    expect(v).toBe(out)
    expect(Array.from(v)).toEqual(Array.from(metric.velocity(p)))
    expect(metric.velocity(p)).not.toBe(metric.velocity(p))
  })
  it('the dense velocity is the dgemv product of the inverse mass matrix, bit for bit', () => {
    const metric = euclideanMetric(dense, 3)
    expect(Array.from(metric.velocity(p))).toEqual(Array.from(dgemv(dense, 3, 3, p)))
  })
  it.each([
    ['dense', dense],
    ['diagonal', diagonal],
  ])('%s: the energy and the criterion use buffers of their own and leave returned velocities alone', (_, imm) => {
    const metric = euclideanMetric(imm, 3)
    const kept = metric.velocity(p)
    const before = Array.from(kept)
    const energy = metric.kineticEnergy(q)
    metric.isTurning(p, q, [1, 1, 1])
    metric.isTurning(q, p, [-1, 2, 0])
    expect(Array.from(kept)).toEqual(before)
    // The energy is p^T M^-1 p / 2 whatever came before.
    const v = metric.velocity(q)
    let want = 0
    for (let i = 0; i < 3; i++) want += (v[i] ?? 0) * (q[i] ?? 0)
    expect(energy).toBe(0.5 * want)
    expect(metric.kineticEnergy(q)).toBe(energy)
  })
  it('the criterion is the same after a run of other calls', () => {
    const metric = euclideanMetric(dense, 3)
    const first = metric.isTurning(p, q, [0.5, -1, 2])
    metric.kineticEnergy(p)
    metric.velocity(q)
    expect(metric.isTurning(p, q, [0.5, -1, 2])).toBe(first)
  })
})
