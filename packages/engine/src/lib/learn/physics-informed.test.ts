import { describe, expect, it } from 'vitest'
import { solveIvp } from '../dynamics/ode/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  item,
  linspace,
  mean,
  mul,
  reshape,
  sqrt,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
} from '../tensor/index.ts'
import { dampedOscillation, physicsInformedOscillator } from './physics-informed.ts'

const oscillator = { frequency: 4, damping: 0.5, initialValue: 1, initialVelocity: 0 }
const grid = reshape(linspace(0, 5, 101), [101, 1])
const truth = dampedOscillation(reshape(grid, [-1]), oscillator)
const apart = (a: TensorLike, b: TensorLike): number => item(sqrt(mean(square(sub(a, b)))) as Tensor)
const start = { x: [[0]], y: [1] }
/** Enough training for the checks that compare runs; the defaults train for longer, to nearer the solution. */
const short = { steps: 600, polish: 600 }
/** Eight times in the first 1.4 of the 5, and the solution there. */
const early = reshape(linspace(0, 1.4, 8), [8, 1])
const measured = dampedOscillation(reshape(early, [-1]), oscillator)

describe('dampedOscillation', () => {
  it('agrees with a numerical integration under, critically and over damped', () => {
    for (const damping of [0.5, 4, 6]) {
      const times = [0.3, 1, 2.5]
      const solved = solveIvp(
        (_t, y) =>
          stack([toFlat(y)[1] as number, -2 * damping * (toFlat(y)[1] as number) - 16 * (toFlat(y)[0] as number)]),
        [0, 2.5],
        [1, -2],
        { rtol: 1e-11, atol: 1e-13, tEval: times },
      )
      const exact = toFlat(dampedOscillation(times, { frequency: 4, damping, initialValue: 1, initialVelocity: -2 }))
      for (const [i, v] of exact.entries()) expect(toFlat(solved.ys[i] as Tensor)[0]).toBeCloseTo(v, 8)
    }
    expect(() => dampedOscillation(0, { ...oscillator, frequency: 0 })).toThrow(/frequency/)
  })
})

describe('physicsInformedOscillator', () => {
  it('finds the whole motion from the start and the equation alone', () => {
    const fitted = physicsInformedOscillator(short).fit(start, { key: key(0) })
    expect(apart(fitted.predict(grid), truth)).toBeLessThan(0.02)
    expect(toFlat(fitted.exact(grid))).toEqual(toFlat(truth))
    // The residual is the equation's, checked here by differences of what the network predicts.
    const h = 1e-4
    const at = [0.7, 2.1, 4]
    const u = (shift: number): number[] => Array.from(toFlat(fitted.predict(at.map((t) => [t + shift]))))
    const [before, now, after] = [u(-h), u(0), u(h)]
    const reported = toFlat(fitted.residual(at.map((t) => [t])))
    for (const [i, r] of reported.entries()) {
      const velocity = ((after[i] as number) - (before[i] as number)) / (2 * h)
      const acceleration = ((after[i] as number) - 2 * (now[i] as number) + (before[i] as number)) / (h * h)
      expect((acceleration + velocity + 16 * (now[i] as number)) / 16).toBeCloseTo(r, 5)
    }
    const again = physicsInformedOscillator(short).revive(fitted.params)
    expect(toFlat(again.predict(grid))).toEqual(toFlat(fitted.predict(grid)))
  })

  it('records the error, the curve and the residual, and changes nothing by recording', () => {
    const settings = { steps: 100, polish: 20 }
    const plain = physicsInformedOscillator(settings).fit(start, { key: key(1) })
    const fitted = physicsInformedOscillator(settings)
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(start, { key: key(1) })
    expect(fitted.params).toEqual(plain.params)
    const seen = fitted.observed
    const errors = toFlat(seen['pinn/error'].values)
    expect(errors.at(-1) as number).toBeLessThan(errors[0] as number)
    expect(errors.at(-1) as number).toBeCloseTo(apart(plain.predict(grid), truth), 10)
    expect((seen['pinn/curve'].values as readonly Tensor[]).at(-1)?.shape).toEqual([101])
    expect((seen['pinn/pointwise'].values as readonly Tensor[]).at(-1)?.shape).toEqual([101])
    expect(fitted.query([[1], [2]]).observed['query/residual'].shape).toEqual([2])
  })

  it('drifts from the solution when the equation weighs too little against the conditions', () => {
    const model = physicsInformedOscillator({ ...short, physicsWeight: 0.001 }).fit(start, { key: key(0) })
    expect(apart(model.predict(grid), truth)).toBeGreaterThan(0.1)
  })

  it('and when it weighs so much that the conditions are not met', () => {
    const model = physicsInformedOscillator({ ...short, physicsWeight: 100_000 }).fit(start, { key: key(0) })
    expect(apart(model.predict(grid), truth)).toBeGreaterThan(0.1)
  })

  it('carries measurements of the early part to the rest, which a network alone cannot', () => {
    const rows = { x: early, y: measured }
    const error = (weights: { physicsWeight?: number; initialWeight?: number }): number =>
      apart(
        physicsInformedOscillator({ ...short, ...weights })
          .fit(rows, { key: key(0) })
          .predict(grid),
        truth,
      )
    expect(error({})).toBeLessThan(0.05)
    expect(error({ physicsWeight: 0, initialWeight: 0 })).toBeGreaterThan(0.5)
  })

  it('takes noise out of measurements by holding to the equation', () => {
    const rows = { x: early, y: add(measured, mul(0.1, normal(key(3), [8]))) }
    const error = (physicsWeight: number): number =>
      apart(
        physicsInformedOscillator({ ...short, physicsWeight })
          .fit(rows, { key: key(0) })
          .predict(grid),
        truth,
      )
    expect(error(10)).toBeLessThan(0.5 * error(0.01))
  })

  it('refuses rows that are not single times', () => {
    expect(() => physicsInformedOscillator().fit({ x: [[0, 1]], y: [1] })).toThrow(/times/)
  })
})
