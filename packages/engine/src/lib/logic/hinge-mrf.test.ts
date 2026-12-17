import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { runAlgorithm } from '../trace/index.ts'
import { type HingePotential, hingeMrfAdmmAlgorithm, hingeMrfMap, hingeMrfObjective } from './hinge-mrf.ts'

const hinge = (weight: number, constant: number, terms: [number, number][], squared = false): HingePotential => ({
  weight,
  constant,
  terms,
  squared,
})

describe('a hard constraint (a weight of Infinity)', () => {
  // y0 + y1 >= 1 must hold, y0 costs 1 and y1 costs 2.
  const potentials = [
    hinge(Number.POSITIVE_INFINITY, 1, [
      [0, -1],
      [1, -1],
    ]),
    hinge(1, 0, [[0, 1]]),
    hinge(2, 0, [[1, 1]]),
  ]

  it('is solved by ADMM, which ends converged', () => {
    const run = runAlgorithm(hingeMrfAdmmAlgorithm(2, potentials), { maxSteps: 500 })
    expect(run.status).toBe('converged')
    expect(run.state.z[0]).toBeCloseTo(1, 3)
    expect(run.state.z[1]).toBeCloseTo(0, 3)
  })

  it('costs nothing where it is satisfied', () => {
    expect(hingeMrfObjective(potentials, [1, 0]).objective).toBe(1)
    expect(hingeMrfObjective(potentials, [0, 0]).objective).toBe(Number.POSITIVE_INFINITY)
  })
})

describe('hingeMrfMap', () => {
  it('has the closed form of competing linear hinges: the heavier one wins', () => {
    const r = hingeMrfMap(1, [hinge(2, -0.2, [[0, 1]]), hinge(1, 0.7, [[0, -1]])])
    expect(r.y[0]).toBeCloseTo(0.2, 6)
    expect(r.objective).toBeCloseTo(0.5, 6)
    expect(r.distances[0]).toBeCloseTo(0, 6)
    expect(r.distances[1]).toBeCloseTo(0.5, 6)
  })

  it('has the closed form of competing squared hinges: y = w2 b / (w1 + w2) for pulls towards 0 and b', () => {
    // minimise w1 y^2 + w2 (b - y)^2 with the potentials max(0, y) and max(0, b - y): y = w2 b / (w1 + w2).
    const w1 = 3
    const w2 = 1
    const b = 0.8
    const r = hingeMrfMap(1, [hinge(w1, 0, [[0, 1]], true), hinge(w2, b, [[0, -1]], true)])
    expect(r.y[0]).toBeCloseTo((w2 * b) / (w1 + w2), 5)
  })

  it('moves a truth value towards its implication: a -> b with a observed at 0.8 and a prior against b', () => {
    // 2 max(0, 0.8 - b) + max(0, b): the implication is heavier, so b = 0.8.
    const r = hingeMrfMap(1, [hinge(2, 0.8, [[0, -1]]), hinge(1, 0, [[0, 1]])])
    expect(r.y[0]).toBeCloseTo(0.8, 6)
  })

  it('keeps the equalities: y0 + y1 = 1 splits by the weights of squared pulls', () => {
    // Pull y0 towards 1 with weight 3 and y1 towards 1 with weight 1 under y0 + y1 = 1: y0 = 3/4.
    const r = hingeMrfMap(2, [hinge(3, 1, [[0, -1]], true), hinge(1, 1, [[1, -1]], true)], {
      equalities: [
        {
          terms: [
            [0, 1],
            [1, 1],
          ],
          constant: -1,
        },
      ],
    })
    expect(r.y[0]).toBeCloseTo(0.75, 5)
    expect(r.y[1]).toBeCloseTo(0.25, 5)
  })

  it('stays in [0, 1] and returns the objective of its own state (property)', () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.record({
            weight: fc.double({ min: 0.1, max: 3, noNaN: true }),
            constant: fc.double({ min: -1, max: 1, noNaN: true }),
            a: fc.double({ min: -1, max: 1, noNaN: true }),
            b: fc.double({ min: -1, max: 1, noNaN: true }),
            squared: fc.boolean(),
          }),
          { minLength: 1, maxLength: 5 },
        ),
        (specs) => {
          const potentials = specs.map((s) =>
            hinge(
              s.weight,
              s.constant,
              [
                [0, s.a],
                [1, s.b],
              ],
              s.squared,
            ),
          )
          const r = hingeMrfMap(2, potentials)
          for (const v of r.y) {
            expect(v).toBeGreaterThanOrEqual(0)
            expect(v).toBeLessThanOrEqual(1)
          }
          expect(r.objective).toBeCloseTo(hingeMrfObjective(potentials, r.y).objective, 12)
          // A grid search cannot beat it by more than the solver's tolerance.
          let best = Number.POSITIVE_INFINITY
          for (let i = 0; i <= 20; i++)
            for (let j = 0; j <= 20; j++)
              best = Math.min(best, hingeMrfObjective(potentials, [i / 20, j / 20]).objective)
          expect(r.objective).toBeLessThanOrEqual(best + 1e-5)
        },
      ),
    )
  })

  it('rejects a negative weight and a variable out of range', () => {
    expect(() => hingeMrfMap(1, [hinge(-1, 0, [[0, 1]])])).toThrow(/non-negative/)
    expect(() => hingeMrfMap(1, [hinge(1, 0, [[3, 1]])])).toThrow(/outside/)
  })
})

describe('consensus ADMM', () => {
  const chain = (squared: boolean): HingePotential[] => [
    // y0 = 1 observed as a prior; implications y_i -> y_{i+1}; a weak prior against each.
    hinge(5, 1, [[0, -1]], squared),
    hinge(
      2,
      0,
      [
        [0, 1],
        [1, -1],
      ],
      squared,
    ),
    hinge(
      2,
      0,
      [
        [1, 1],
        [2, -1],
      ],
      squared,
    ),
    hinge(0.5, 0, [[0, 1]], squared),
    hinge(0.5, 0, [[1, 1]], squared),
    hinge(0.5, 0, [[2, 1]], squared),
  ]

  for (const squared of [false, true])
    it(`agrees with the exact solver in objective (${squared ? 'squared' : 'linear'} hinges)`, () => {
      const exact = hingeMrfMap(3, chain(squared))
      const admm = hingeMrfMap(3, chain(squared), { solver: 'admm', maxIterations: 20000 })
      expect(admm.objective).toBeCloseTo(exact.objective, 2)
      if (squared) for (const [i, v] of admm.y.entries()) expect(v).toBeCloseTo(exact.y[i] as number, 2)
    })

  it('honours equalities through the local projections', () => {
    const potentials = [hinge(3, 1, [[0, -1]], true), hinge(1, 1, [[1, -1]], true)]
    const r = hingeMrfMap(2, potentials, {
      solver: 'admm',
      equalities: [
        {
          terms: [
            [0, 1],
            [1, 1],
          ],
          constant: -1,
        },
      ],
      maxIterations: 20000,
      absoluteTolerance: 1e-8,
      relativeTolerance: 1e-6,
    })
    expect(r.y[0]).toBeCloseTo(0.75, 3)
    expect(r.y[1]).toBeCloseTo(0.25, 3)
  })

  it('is a traced algorithm whose residuals fall and whose objective approaches the optimum', () => {
    const run = runAlgorithm(hingeMrfAdmmAlgorithm(3, chain(true)), { maxSteps: 400 })
    expect(run.status).toBe('converged')
    expect(run.state.primal).toBeLessThan(1e-2)
    expect(run.state.objective).toBeCloseTo(hingeMrfMap(3, chain(true)).objective, 2)
  })

  it('agrees with the exact solver on random squared problems (property)', () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.record({
            weight: fc.double({ min: 0.5, max: 3, noNaN: true }),
            constant: fc.double({ min: -0.5, max: 0.5, noNaN: true }),
            a: fc.double({ min: -1, max: 1, noNaN: true }),
            b: fc.double({ min: -1, max: 1, noNaN: true }),
          }),
          { minLength: 2, maxLength: 5 },
        ),
        (specs) => {
          const potentials = specs.map((s) =>
            hinge(
              s.weight,
              s.constant,
              [
                [0, s.a],
                [1, s.b],
              ],
              true,
            ),
          )
          const exact = hingeMrfMap(2, potentials)
          const admm = hingeMrfMap(2, potentials, {
            solver: 'admm',
            maxIterations: 20000,
            absoluteTolerance: 1e-7,
            relativeTolerance: 1e-5,
          })
          expect(admm.objective).toBeLessThanOrEqual(exact.objective + 5e-3)
          expect(admm.objective).toBeGreaterThanOrEqual(exact.objective - 1e-6)
        },
      ),
      { numRuns: 25 },
    )
  })
})
