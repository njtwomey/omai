import { describe, expect, it } from 'vitest'
import { tensor, toArray } from '../../tensor/index.ts'
import { diracField, diracGan, diracGradients } from './dirac-gan.ts'

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x))
const radius = (theta: number[], psi: number[]): number[] => theta.map((t, i) => Math.hypot(t, psi[i] as number))

describe('diracGradients', () => {
  it('are the derivatives of the non-saturating losses: -psi sigma(-theta psi) and theta sigma(theta psi) + gamma psi', () => {
    const [gTheta, gPsi] = diracGradients(1, 2, { r1: 0.5 })
    expect(gTheta).toBeCloseTo(-2 * sigmoid(-2), 12)
    expect(gPsi).toBeCloseTo(sigmoid(2) + 0.5 * 2, 12)
  })

  it('are the minimax derivatives for the minimax objective: the generator minimises -softplus(theta psi)', () => {
    const [gTheta, gPsi] = diracGradients(1, 2, { objective: 'minimax' })
    expect(gTheta).toBeCloseTo(-2 * sigmoid(2), 12)
    expect(gPsi).toBeCloseTo(sigmoid(2), 12)
  })

  it('vanish at the equilibrium (0, 0)', () => {
    const [gTheta, gPsi] = diracGradients(0, 0, { r1: 3 })
    expect(gTheta).toBeCloseTo(0, 14)
    expect(gPsi).toBeCloseTo(0, 14)
  })
})

describe('diracField', () => {
  it('is minus the gradients, point by point, in the shape of its input', () => {
    const f = diracField(
      tensor([
        [1, 0],
        [0, -1],
      ]),
      tensor([
        [2, 1],
        [1, 1],
      ]),
      { r1: 0.5 },
    )
    const theta = toArray(f.theta) as number[][]
    const psi = toArray(f.psi) as number[][]
    for (const [i, [t, p]] of [
      [1, 2],
      [0, 1],
      [0, 1],
      [-1, 1],
    ].entries()) {
      const [gt, gp] = diracGradients(t as number, p as number, { r1: 0.5 })
      expect(theta[Math.floor(i / 2)]?.[i % 2]).toBeCloseTo(-gt, 12)
      expect(psi[Math.floor(i / 2)]?.[i % 2]).toBeCloseTo(-gp, 12)
    }
  })

  it('rotates around the equilibrium: theta follows psi / 2 and psi runs against theta / 2', () => {
    const f = diracField([0, 0], [1, 0], {})
    expect(toArray(f.theta)).toEqual([0.5, 0])
    for (const v of toArray(f.psi) as number[]) expect(v).toBeCloseTo(0, 14)
    const g = diracField([1e-9], [0], {})
    expect((toArray(g.psi) as number[])[0]).toBeCloseTo(-0.5e-9, 18)
  })

  it('rejects points of different shapes', () => {
    expect(() => diracField([0, 0], [0, 0, 0], {})).toThrow(/differ/)
  })
})

describe('diracGan', () => {
  it('stays at the equilibrium and starts where it is told to', () => {
    expect(toArray(diracGan({ rate: 0.1, steps: 3, start: [0, 0] }).theta)).toEqual([0, 0, 0, 0])
    expect(toArray(diracGan({ rate: 0.1, steps: 0, start: [0.3, -0.2] }).psi)).toEqual([-0.2])
  })

  it('takes simultaneous steps from the same point and alternating ones against the updated discriminator', () => {
    const h = 0.25
    const [gTheta, gPsi] = diracGradients(1, 2, {})
    const sim = diracGan({ rate: h, steps: 1, start: [1, 2] })
    expect((toArray(sim.theta) as number[])[1]).toBeCloseTo(1 - h * gTheta, 12)
    expect((toArray(sim.psi) as number[])[1]).toBeCloseTo(2 - h * gPsi, 12)
    const alt = diracGan({ rate: h, steps: 1, start: [1, 2], order: 'alternating' })
    const psi1 = 2 - h * gPsi
    expect((toArray(alt.psi) as number[])[1]).toBeCloseTo(psi1, 12)
    expect((toArray(alt.theta) as number[])[1]).toBeCloseTo(1 - h * diracGradients(1, psi1, {})[0], 12)
  })

  it('spirals away from the equilibrium without a penalty, by 1 + (h / 2)^2 in squared radius per step', () => {
    // Linearised at the origin: theta' = psi / 2, psi' = -theta / 2, a rotation that explicit Euler inflates.
    const h = 0.5
    const run = diracGan({ rate: h, steps: 40, start: [1e-3, 0] })
    const r = radius(toArray(run.theta) as number[], toArray(run.psi) as number[])
    expect(Math.log((r.at(-1) as number) / (r[0] as number))).toBeCloseTo(20 * Math.log(1 + (h / 2) ** 2), 3)
  })

  it('converges to the equilibrium under R1, whatever the update order', () => {
    for (const order of ['simultaneous', 'alternating'] as const) {
      const run = diracGan({ rate: 0.5, steps: 200, start: [1, 1], r1: 1, order })
      const r = radius(toArray(run.theta) as number[], toArray(run.psi) as number[])
      expect(r.at(-1) as number).toBeLessThan(0.05 * (r[0] as number))
    }
  })

  it('circles the equilibrium without growing when the updates alternate', () => {
    const run = diracGan({ rate: 0.5, steps: 200, start: [1e-3, 0], order: 'alternating' })
    const r = radius(toArray(run.theta) as number[], toArray(run.psi) as number[])
    expect(Math.max(...r)).toBeLessThan(1.3 * (r[0] as number))
    expect(Math.min(...r.slice(20))).toBeGreaterThan(0.7 * (r[0] as number))
  })

  it('with the Wasserstein objective the squared radius grows by exactly 1 + h^2 per step, simultaneous steps', () => {
    // L_G = -theta psi and L_D = theta psi: theta' = theta + h psi, psi' = psi - h theta, a rotation inflated by sqrt(1 + h^2).
    const h = 0.1
    const run = diracGan({ rate: h, steps: 10, start: [1, 0], objective: 'wasserstein' })
    const r = radius(toArray(run.theta) as number[], toArray(run.psi) as number[])
    expect((r.at(-1) as number) ** 2).toBeCloseTo((1 + h * h) ** 10, 12)
  })

  it('stops early when a run leaves the bound', () => {
    const run = diracGan({ rate: 1, steps: 500, start: [1, 1], bound: 5, objective: 'wasserstein' })
    const theta = toArray(run.theta) as number[]
    const psi = toArray(run.psi) as number[]
    expect(theta.length).toBeLessThan(20)
    expect(psi).toHaveLength(theta.length)
    expect(Math.max(Math.abs(theta.at(-1) as number), Math.abs(psi.at(-1) as number))).toBeGreaterThan(5)
  })

  it('rejects a rate that is not positive and steps that are not a count', () => {
    expect(() => diracGan({ rate: 0, steps: 1 })).toThrow(/rate/)
    expect(() => diracGan({ rate: 0.1, steps: -1 })).toThrow(/steps/)
  })
})
