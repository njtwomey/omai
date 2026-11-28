import { describe, expect, it } from 'vitest'
import { expectInvariant, expectMoments, gaussian2, standardNormal } from '../../../testing/sampling.ts'
import { key, normal } from '../../random/index.ts'
import { type Tensor, toFlat } from '../../tensor/index.ts'
import { numericTarget } from '../target.ts'
import { hmc, hmcAdaptation, hmcKernel, hmcState } from './hmc.ts'

function correlatedDraws(n: number, rho: number): Float64Array {
  const z = normal(key(7), [n, 2]).data
  return Float64Array.from({ length: 2 * n }, (_, k) => {
    const i = Math.floor(k / 2)
    const a = z[2 * i] ?? 0
    return k % 2 === 0 ? a : rho * a + Math.sqrt(1 - rho * rho) * (z[2 * i + 1] ?? 0)
  })
}

describe('hmcKernel', () => {
  const target = gaussian2([0, 0], [1, 1], 0.8)

  it('records the trajectory of a transition: on a unit Gaussian the leapfrog is the linear map of the oscillator', () => {
    // H = (x^2 + p^2) / 2: one leapfrog step of size e maps (x, p) to
    // x' = (1 - e^2 / 2) x + e p, p' = -e (1 - e^2 / 4) x + (1 - e^2 / 2) p.
    const e = 0.3
    const L = 6
    const plain = hmcKernel(standardNormal(1), { stepSize: e, numIntegrationSteps: L })
    const traced = hmcKernel(standardNormal(1), { stepSize: e, numIntegrationSteps: L, recordTrajectory: true })
    const start = traced.init([0.7])
    const t = traced.step(key(9), start)
    expect(plain.step(key(9), plain.init([0.7])).state.position).toEqual(t.state.position)
    expect(plain.step(key(9), plain.init([0.7])).info.trajectory).toBeUndefined()
    const path = t.info.trajectory
    expect(path?.positions.shape).toEqual([L + 1, 1])
    const xs = toFlat(path?.positions as Tensor)
    const ps = toFlat(path?.momenta as Tensor)
    let x = 0.7
    let p = ps[0] ?? 0
    for (let i = 1; i <= L; i++) {
      const nx = (1 - (e * e) / 2) * x + e * p
      p = -e * (1 - (e * e) / 4) * x + (1 - (e * e) / 2) * p
      x = nx
      expect(xs[i]).toBeCloseTo(x, 12)
      expect(ps[i]).toBeCloseTo(p, 12)
    }
    // Energies are -log p(x) + p^2 / 2 up to the target's constant; the error is the last minus the first.
    const energies = toFlat(path?.energies as Tensor)
    const constant = (energies[0] ?? 0) - ((xs[0] ?? 0) ** 2 + (ps[0] ?? 0) ** 2) / 2
    for (const [i, h] of energies.entries())
      expect(h - constant).toBeCloseTo(((xs[i] ?? 0) ** 2 + (ps[i] ?? 0) ** 2) / 2, 12)
    expect(path?.energyError).toBeCloseTo((energies[L] ?? 0) - (energies[0] ?? 0), 12)
    expect(Math.abs(path?.energyError ?? 1)).toBeLessThan(0.05)
    if (t.info.accepted) expect(t.state.position[0]).toBeCloseTo(xs[L] ?? 0, 12)
  })

  it('leaves a correlated Gaussian invariant', () => {
    const k = hmcKernel(target, { stepSize: 0.25, numIntegrationSteps: 8 })
    expectInvariant(k, correlatedDraws(1500, 0.8), { mean: [0, 0], sd: [1, 1] }, { key: key(1) })
  })

  it('stays invariant with the Yoshida integrator and a diagonal mass matrix', () => {
    const k = hmcKernel(target, {
      stepSize: 0.4,
      numIntegrationSteps: 5,
      integrator: 'yoshida',
      inverseMassMatrix: [0.8, 1.2],
    })
    expectInvariant(k, correlatedDraws(1500, 0.8), { mean: [0, 0], sd: [1, 1] }, { key: key(2) })
  })

  it('flags divergences when the energy error explodes, and rejects', () => {
    const narrow = numericTarget((x) => (-0.5 * (x[0] ?? 0) ** 2) / 1e-4, 1, { grad: (x) => [-(x[0] ?? 0) / 1e-4] })
    const k = hmcKernel(narrow, { stepSize: 1, numIntegrationSteps: 20 })
    const t = k.step(key(3), k.init([0.01]))
    expect(t.info.divergent).toBe(true)
    expect(t.info.accepted).toBe(false)
    expect(t.info.acceptanceRate).toBe(0)
  })

  it('stops integrating once the log density leaves the support', () => {
    const halfLine = numericTarget((x) => ((x[0] ?? 0) > 0 ? -(x[0] ?? 0) : Number.NEGATIVE_INFINITY), 1, {
      grad: () => [-1],
    })
    const k = hmcKernel(halfLine, { stepSize: 0.5, numIntegrationSteps: 50 })
    const t = k.step(key(4), { position: Float64Array.from([0.01]), logDensity: -0.01, grad: Float64Array.from([-1]) })
    expect(t.info.numSteps).toBeLessThan(50)
    expect(t.state.position[0]).toBeGreaterThan(0)
  })

  it('needs a gradient, a positive step size and a sensible number of steps', () => {
    expect(() =>
      hmcKernel(
        numericTarget(() => 0, 1),
        { stepSize: 0.1, numIntegrationSteps: 1 },
      ),
    ).toThrow()
    expect(() => hmcKernel(target, { stepSize: -1, numIntegrationSteps: 1 })).toThrow()
    expect(() => hmcKernel(target, { stepSize: 0.1, numIntegrationSteps: 0 })).toThrow()
    expect(() => hmcState(target, [1])).toThrow()
  })
})

describe('hmc (window adaptation and chains)', () => {
  it('samples a 4-D standard normal with tuned step size', () => {
    const c = hmc(standardNormal(4), {
      key: key(5),
      numIntegrationSteps: 8,
      numChains: 2,
      numWarmup: 200,
      numDraws: 300,
    })
    expectMoments(c, { mean: [0, 0, 0, 0], sd: [1, 1, 1, 1] })
    expect(c.stats.energy).toBeDefined()
  })

  it('adapts a scaled Gaussian: the inverse mass matrix finds the variances', () => {
    const t = gaussian2([2, -3], [0.1, 5], 0)
    const adapt = hmcAdaptation(t, { numIntegrationSteps: 6 })
    const w = adapt.run(Float64Array.from([2, -3]), { key: key(6), numWarmup: 400 })
    const m = (w.parameters as { inverseMassMatrix: number[] }).inverseMassMatrix
    expect((m[0] ?? 0) / 0.01).toBeGreaterThan(0.4)
    expect((m[0] ?? 0) / 0.01).toBeLessThan(2.5)
    expect((m[1] ?? 0) / 25).toBeGreaterThan(0.4)
    expect((m[1] ?? 0) / 25).toBeLessThan(2.5)
  })
})
