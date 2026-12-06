import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { ddot } from '../numerics/linalg/index.ts'
import { trpoLineSearch, trpoStep } from './policy-gradient.ts'

describe('trpoLineSearch', () => {
  // Maximise -x^2 from x = 1; the quadratic KL from the old point is (x - 1)^2 / 2.
  const surrogate = ([x]: readonly number[]): number => -((x ?? 0) ** 2)
  const kl = ([x]: readonly number[]): number => ((x ?? 0) - 1) ** 2 / 2

  it('backtracks past a step that leaves the trust region to the first fraction inside it', () => {
    const r = trpoLineSearch([1], [-3], { surrogate, kl, maxKl: 2, shrink: 0.5 })
    expect(r.accepted).toBe(true)
    expect(r.fraction).toBe(0.5)
    expect(r.theta).toEqual([-0.5])
    expect(r.trials.map((t) => t.fraction)).toEqual([1, 0.5])
    expect(r.trials.map((t) => t.accepted)).toEqual([false, true])
    // The first trial is x = -2: KL 4.5 and the surrogate falls from -1 to -4.
    expect(r.trials[0]?.kl).toBeCloseTo(4.5, 12)
    expect(r.trials[0]?.improvement).toBeCloseTo(-3, 12)
    expect(r.trials[1]?.kl).toBeCloseTo(1.125, 12)
    expect(r.trials[1]?.improvement).toBeCloseTo(0.75, 12)
  })

  it('rejects a step inside the region that does not improve the surrogate, and keeps theta when every trial fails', () => {
    // The step goes uphill in x: the surrogate falls for every fraction.
    const r = trpoLineSearch([1], [1], { surrogate, kl, maxKl: 100, shrink: 0.5, maxSteps: 4 })
    expect(r.accepted).toBe(false)
    expect(r.fraction).toBe(0)
    expect(r.theta).toEqual([1])
    expect(r.trials).toHaveLength(4)
    expect(r.trials.every((t) => t.kl < 100 && t.improvement < 0)).toBe(true)
  })

  it('takes the fractions 1, shrink, shrink^2, ... (0.8 by default) and at most ten trials', () => {
    const r = trpoLineSearch([0], [1], { surrogate: () => 0, kl: () => 0, maxKl: 1 })
    expect(r.trials).toHaveLength(10)
    expect(r.trials[3]?.fraction).toBeCloseTo(0.8 ** 3, 12)
  })

  it('evaluates the surrogate at theta only when no baseline is given', () => {
    let calls = 0
    const counting = (x: readonly number[]): number => {
      calls += 1
      return surrogate(x)
    }
    trpoLineSearch([1], [1], { surrogate: counting, kl, maxKl: 100, maxSteps: 3 })
    expect(calls).toBe(4)
    calls = 0
    trpoLineSearch([1], [1], { surrogate: counting, kl, maxKl: 100, maxSteps: 3, baseline: -1 })
    expect(calls).toBe(3)
  })

  it('accepts the trpoStep of a quadratic problem after one backtrack: KL of the fraction f is f^2 maxKl', () => {
    // F = diag(4, 1); surrogate g . theta; KL = 1/2 theta F theta.
    const F = [4, 1]
    const g = [1, 2]
    const delta = 0.02
    const { step } = trpoStep((v) => v.map((x, i) => (F[i] ?? 0) * x), g, { maxKl: delta, damping: 0 })
    const klOf = (t: readonly number[]): number => 0.5 * t.reduce((acc, x, i) => acc + (F[i] ?? 0) * x * x, 0)
    // The full step lies on the boundary of the region.
    expect(klOf(step)).toBeCloseTo(delta, 10)
    const r = trpoLineSearch([0, 0], step, { surrogate: (t) => ddot(g, t), kl: klOf, maxKl: delta * 0.999 })
    expect(r.trials.map((t) => t.accepted)).toEqual([false, true])
    expect(r.fraction).toBeCloseTo(0.8, 12)
    expect(r.trials[1]?.kl).toBeCloseTo(0.64 * delta, 10)
    expect(r.trials[1]?.improvement).toBeCloseTo(0.8 * ddot(g, step), 10)
  })

  it('returns an accepted trial that is inside the region, improving and on the ray of the step (property)', () => {
    fc.assert(
      fc.property(
        fc.array(fc.double({ min: -3, max: 3, noNaN: true }), { minLength: 2, maxLength: 4 }),
        fc.double({ min: 0.3, max: 0.95, noNaN: true }),
        fc.double({ min: 0.01, max: 5, noNaN: true }),
        (theta, shrink, maxKl) => {
          // The surrogate is -|theta - target|^2 with the target at the origin, KL half the squared distance moved.
          const step = theta.map((x) => -1.7 * x)
          const sq = (t: readonly number[]): number => t.reduce((acc, x) => acc + x * x, 0)
          const dist = (t: readonly number[]): number =>
            0.5 * t.reduce((acc, x, i) => acc + (x - (theta[i] ?? 0)) ** 2, 0)
          const r = trpoLineSearch(theta, step, { surrogate: (t) => -sq(t), kl: dist, maxKl, shrink })
          expect(r.trials.length).toBeLessThanOrEqual(10)
          r.trials.forEach((t, i) => {
            expect(t.fraction).toBeCloseTo(shrink ** i, 12)
            // Only the last trial can be accepted.
            expect(t.accepted).toBe(i === r.trials.length - 1 && r.accepted)
          })
          if (r.accepted) {
            const t = r.trials[r.trials.length - 1]
            expect((t?.kl ?? Infinity) < maxKl && (t?.improvement ?? -1) > 0).toBe(true)
            for (const [i, x] of r.theta.entries())
              expect(x).toBeCloseTo((theta[i] ?? 0) + r.fraction * (step[i] ?? 0), 12)
          } else {
            expect(r.theta).toEqual(theta)
            expect(r.fraction).toBe(0)
          }
        },
      ),
    )
  })
})
