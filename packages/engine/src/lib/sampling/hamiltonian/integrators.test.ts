import { describe, expect, it } from 'vitest'
import { dgemv } from '../../numerics/linalg/index.ts'
import { foldIn, key } from '../../random/index.ts'
import { add, mul, neg, square, sum, type Value } from '../../tensor/index.ts'
import { target } from '../target.ts'
import { euclideanMetric, hamiltonianTrajectory, integrator, integratorState } from './integrators.ts'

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

describe('what a metric and an integrator must satisfy', () => {
  it.each([
    ['dense', dense],
    ['diagonal', diagonal],
  ])('%s: drawn momenta have the covariance M, the inverse of the inverse mass matrix', (_, imm) => {
    const metric = euclideanMetric(imm, 3)
    const draws = 4000
    const cov = new Float64Array(9)
    for (let i = 0; i < draws; i++) {
      const m = metric.sampleMomentum(foldIn(key(3), i))
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++) cov[a * 3 + b] = (cov[a * 3 + b] ?? 0) + ((m[a] ?? 0) * (m[b] ?? 0)) / draws
    }
    // M^-1 e_j = column j of the inverse mass matrix: M times it must be the identity, so cov times M^-1 is the identity.
    const full = imm.length === 9 ? imm : [imm[0] ?? 0, 0, 0, 0, imm[1] ?? 0, 0, 0, 0, imm[2] ?? 0]
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) {
        let s = 0
        for (let c = 0; c < 3; c++) s += (cov[a * 3 + c] ?? 0) * (full[c * 3 + b] ?? 0)
        expect(Math.abs(s - (a === b ? 1 : 0))).toBeLessThan(0.15)
      }
  })

  it('a Yoshida trajectory under a dense metric conserves the energy to the order of the step', () => {
    const quartic = target((x: Value) => neg(add(sum(mul(square(square(x)), 0.25)), mul(sum(x), 0.5))), 3)
    const metric = euclideanMetric(dense, 3)
    const start = integratorState(quartic, [-0.3, 0.1, 0.6], [0.8, 0.2, -0.4])
    const energy = (s: { logDensity: number; momentum: ArrayLike<number> }): number =>
      -s.logDensity + metric.kineticEnergy(s.momentum)
    const path = hamiltonianTrajectory(integrator(quartic, metric, 'yoshida'), start, 0.2, 8)
    expect(path).toHaveLength(9)
    for (const s of path) expect(Math.abs(energy(s) - energy(start))).toBeLessThan(1e-2)
  })
})
