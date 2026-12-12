import { describe, expect, it } from 'vitest'
import { eigvalsh, expm } from '../numerics/linalg/index.ts'
import { abs, add, item, matmul, max, mul, sub, swapaxes, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { scaleKernel } from './kernel.ts'
import { discretise, maternStateSpace, stateSpaceCovariance } from './state-space.ts'
import { maternKernel } from './stationary.ts'

const orders = [0.5, 1.5, 2.5] as const
const lags = [0, 0.2, 0.9, 1.7, 4]

describe('maternStateSpace', () => {
  it('has the Matérn covariance: the output covariance H exp(F tau) Pinf H^T is variance times the kernel, for every order', () => {
    for (const nu of orders) {
      const model = maternStateSpace({ nu, lengthScale: 1.7, variance: 2.2 })
      const fromState = toFlat(stateSpaceCovariance(model, lags))
      const kernel = scaleKernel(maternKernel({ nu, lengthScale: 1.7 }), 2.2)
      const direct = toFlat(
        kernel.k(
          lags.map((t) => [t]),
          [[0]],
        ),
      )
      for (const [i, v] of direct.entries()) expect(fromState[i]).toBeCloseTo(v, 13)
    }
  })

  it('satisfies the Lyapunov equation F Pinf + Pinf F^T + L Qc L^T = 0, which fixes Pinf and Qc against each other', () => {
    for (const nu of orders) {
      const { F, L, Qc, Pinf } = maternStateSpace({ nu, lengthScale: 0.6, variance: 3 })
      const drift = add(matmul(F, Pinf), matmul(Pinf, swapaxes(F, 0, 1)))
      const noise = mul(matmul(L, swapaxes(L, 0, 1)), item(Qc))
      expect(item(max(abs(add(drift, noise))))).toBeLessThan(1e-12)
    }
  })

  it('has the size of the state: nu + 1/2', () => {
    expect(orders.map((nu) => maternStateSpace({ nu }).order)).toEqual([1, 2, 3])
    expect(maternStateSpace({ nu: 2.5 }).F.shape).toEqual([3, 3])
  })

  it('refuses a smoothness without a finite state and a scale that is not positive', () => {
    expect(() => maternStateSpace({ nu: 1 as 0.5 })).toThrow(/nu must be/)
    expect(() => maternStateSpace({ nu: 0.5, lengthScale: 0 })).toThrow(/positive/)
    expect(() => maternStateSpace({ nu: 0.5, variance: -1 })).toThrow(/positive/)
  })
})

describe('discretise', () => {
  it('is the exponential for the Ornstein-Uhlenbeck process: A = exp(-dt / l), Q = variance (1 - A^2)', () => {
    const { A, Q } = discretise(maternStateSpace({ nu: 0.5, lengthScale: 2, variance: 3 }), 1.5)
    const a = Math.exp(-0.75)
    expect(item(A)).toBeCloseTo(a, 14)
    expect(item(Q)).toBeCloseTo(3 * (1 - a * a), 14)
  })

  it('composes: transitions multiply and the noise adds up through the transition', () => {
    for (const nu of orders) {
      const model = maternStateSpace({ nu, lengthScale: 1.1 })
      const [s, t] = [0.4, 0.9] as const
      const first = discretise(model, s)
      const second = discretise(model, t)
      const whole = discretise(model, s + t)
      expect(item(max(abs(sub(whole.A, matmul(second.A, first.A)))))).toBeLessThan(1e-12)
      const carried = add(matmul(second.A, matmul(first.Q, swapaxes(second.A, 0, 1))), second.Q)
      expect(item(max(abs(sub(whole.Q, carried))))).toBeLessThan(1e-12)
    }
  })

  it('has positive semi-definite process noise, and a zero gap changes nothing', () => {
    const model = maternStateSpace({ nu: 2.5, lengthScale: 0.8 })
    expect(Math.min(...toFlat(eigvalsh(discretise(model, 0.3).Q)))).toBeGreaterThan(-1e-12)
    const zero = discretise(model, 0)
    expect(toArray(zero.A)).toEqual(toArray(expm(mul(model.F, 0))))
    expect(item(max(abs(zero.Q as Tensor)))).toBeLessThan(1e-15)
    expect(() => discretise(model, -1)).toThrow(/gap/)
  })
})
