import { describe, expect, it } from 'vitest'
import { expm } from '../../numerics/linalg/index.ts'
import { asTensor, matmul, slice, tensor, toArray, type Value } from '../../tensor/index.ts'
import { kalmanFilter } from './kalman.ts'
import { constantVelocityModel } from './tracking.ts'

const rows = (v: unknown): number[][] => toArray(v as Value) as number[][]

describe('constantVelocityModel', () => {
  it('lays the state out as positions then velocities, with one block per axis', () => {
    const model = constantVelocityModel({
      dim: 2,
      dt: 0.5,
      q: 2,
      measurementStd: 0.3,
      positionStd: 2,
      velocityStd: 0.5,
    })
    expect(rows(model.F)).toEqual([
      [1, 0, 0.5, 0],
      [0, 1, 0, 0.5],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ])
    expect(rows(model.H)).toEqual([
      [1, 0, 0, 0],
      [0, 1, 0, 0],
    ])
    const q = rows(model.Q)
    expect(q[0]?.[0]).toBeCloseTo((2 * 0.5 ** 3) / 3, 14)
    expect(q[0]?.[2]).toBeCloseTo((2 * 0.5 ** 2) / 2, 14)
    expect(q[2]?.[2]).toBeCloseTo(2 * 0.5, 14)
    expect(q[0]?.[1]).toBe(0)
    expect(q[0]?.[3]).toBe(0)
    const r = rows(model.R)
    expect(r[0]?.[0]).toBeCloseTo(0.09, 14)
    expect(r[0]?.[1]).toBe(0)
    const p0 = rows(model.P0)
    expect([p0[0]?.[0], p0[1]?.[1], p0[2]?.[2], p0[3]?.[3]]).toEqual([4, 4, 0.25, 0.25])
  })

  it('has the process noise of the continuous white-noise acceleration model, by the Van Loan integral', () => {
    // Q = F int_0^dt exp(-A s) G q G^T exp(-A^T s) ds, read from the upper right block of exp(dt [[-A, q G G^T], [0, A^T]]).
    for (const [dt, q] of [
      [1, 1],
      [0.3, 2.5],
      [2, 0.1],
    ] as const) {
      const big = expm(
        tensor([
          [0, -dt, 0, 0],
          [0, 0, 0, q * dt],
          [0, 0, 0, 0],
          [0, 0, dt, 0],
        ]),
      )
      const upperRight = slice(big, [0, 2], [2, 4])
      const reference = rows(
        matmul(
          tensor([
            [1, dt],
            [0, 1],
          ]),
          upperRight,
        ),
      )
      const model = constantVelocityModel({ dim: 1, dt, q })
      const got = rows(model.Q)
      for (const i of [0, 1]) {
        for (const j of [0, 1]) expect(got[i]?.[j]).toBeCloseTo(reference[i]?.[j] ?? Number.NaN, 12)
      }
    }
  })

  it('lets the Kalman filter recover the velocity of a noiseless straight track in any dimension', () => {
    for (const dim of [1, 2, 3]) {
      const model = constantVelocityModel({
        dim,
        dt: 0.5,
        q: 0,
        measurementStd: 1e-4,
        positionStd: 10,
        velocityStd: 10,
      })
      const velocity = Array.from({ length: dim }, (_, a) => a + 1)
      const track = Array.from({ length: 8 }, (_, t) => velocity.map((v, a) => 2 * a + v * 0.5 * (t + 1)))
      const out = kalmanFilter(model, tensor(track))
      const last = rows(out.means).at(-1) ?? []
      velocity.forEach((v, a) => {
        expect(last[dim + a]).toBeCloseTo(v, 3)
        expect(last[a]).toBeCloseTo(2 * a + v * 0.5 * 8, 3)
      })
    }
  })

  it('starts from the given positions with zero velocity, or from a whole state', () => {
    expect(toArray(asTensor(constantVelocityModel({ dim: 2, x0: [3, 4] }).x0))).toEqual([3, 4, 0, 0])
    expect(toArray(asTensor(constantVelocityModel({ dim: 2, x0: [3, 4, 5, 6] }).x0))).toEqual([3, 4, 5, 6])
    expect(toArray(asTensor(constantVelocityModel({ dim: 2 }).x0))).toEqual([0, 0, 0, 0])
  })

  it('refuses a dimension that is not a positive integer, non-positive spreads and a first state of the wrong length', () => {
    for (const bad of [
      { dim: 0 },
      { dim: 1.5 },
      { dt: 0 },
      { q: -1 },
      { measurementStd: 0 },
      { positionStd: -1 },
      { velocityStd: 0 },
    ]) {
      expect(() => constantVelocityModel(bad)).toThrow(expect.objectContaining({ code: 'value' }))
    }
    expect(() => constantVelocityModel({ dim: 2, x0: [1, 2, 3] })).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
