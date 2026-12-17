/** The solver asked for is the solver that runs: coordinate descent by either name, and nothing under an unknown one. */

import { describe, expect, it } from 'vitest'
import { families } from '../dists/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { designOf } from './design.ts'
import { linearModel } from './model.ts'
import { type GlmDesignProblem, type LinearSolver, solveGlm } from './solvers.ts'

const x = [
  [0, 1],
  [1, 0],
  [2, 1],
  [3, 0],
  [4, 1],
  [5, 0],
  [6, 1],
  [7, 0],
]
const y = [0, 0, 1, 0, 1, 0, 1, 1]
const names = ['coordinate-descent', { kind: 'coordinateDescent' }] as const
const fitted = (hyper: Parameters<typeof linearModel>[0]) => linearModel(hyper).fit({ x, y }).params

describe('coordinate descent as the solver of a linear model', () => {
  describe.each(['gaussian', 'binomial', 'poisson'] as const)('for a %s model without an L1 part', (family) => {
    const reference = fitted({ family, alpha: 0.01, solver: { kind: 'newton', gradTol: 1e-12 } })
    it.each(names)('runs under the name %s and reaches the optimum', (solver) => {
      const f = fitted({ family, alpha: 0.01, solver })
      expect([f.solver, f.converged]).toEqual(['coordinateDescent', true])
      // The sweep also stops when the objective no longer moves, so the coefficients agree to about 1e-5.
      f.coef.forEach((v, j) => {
        expect(v).toBeCloseTo(reference.coef[j] ?? Number.NaN, 4)
      })
      expect(f.intercept).toBeCloseTo(reference.intercept, 4)
    })
  })

  it.each(['gaussian', 'binomial'] as const)('means one thing by both names with an L1 part (%s)', (family) => {
    const [named, configured] = names.map((solver) => fitted({ family, alpha: 0.05, l1Ratio: 0.5, solver }))
    expect(configured).toEqual(named)
  })

  it('takes the knobs of the sweep when the objective is smooth, and refuses them with an L1 part', () => {
    const solver = { kind: 'coordinateDescent', order: 'random', update: 'newton' }
    expect(fitted({ family: 'binomial', alpha: 0.01, solver }).solver).toBe('coordinateDescent')
    expect(() => fitted({ family: 'binomial', alpha: 0.01, l1Ratio: 1, solver })).toThrow(/no knobs with an L1/)
  })

  it('can be watched sweep by sweep', () => {
    const { observed, params } = linearModel({ family: 'binomial', alpha: 0.01, solver: { kind: 'coordinateDescent' } })
      .withObservables({
        fit: {
          'solver/coefficients': true,
          'solver/objective': true,
          'solver/gradNorm': true,
          'solver/maxChange': true,
        },
      })
      .fit({ x, y })
    const objective = toFlat(observed['solver/objective'].values)
    expect(objective).toHaveLength(params.iterations)
    expect(objective.at(-1)).toBeLessThan(objective[0] ?? Number.NaN)
    // The descent's own record: the largest change of a coordinate in each sweep.
    expect(toFlat(observed['solver/maxChange'].values)).toHaveLength(params.iterations)
    const coefficients = observed['solver/coefficients'].values
    expect(coefficients).toHaveLength(params.iterations)
    expect(toFlat(coefficients.at(-1) as Tensor)).toEqual(params.coef)
  })
})

describe('a mode named by a string alone', () => {
  it.each(['newton', 'bfgs', 'coordinateDescent'])('runs %s and not IRLS', (name) => {
    const f = fitted({ family: 'binomial', alpha: 0.01, solver: name as LinearSolver })
    expect([f.solver, f.converged]).toEqual([name, true])
  })
})

describe('a solver that there is not', () => {
  it.each([
    ['a kind', { kind: 'coordinate' }],
    ['a name', 'coordinate' as LinearSolver],
  ])('is refused when it is %s nobody knows, not run as IRLS', (_what, solver) => {
    expect(() => fitted({ family: 'binomial', solver })).toThrow(/unknown solver/)
  })

  it('is refused by solveGlm too', () => {
    const problem: GlmDesignProblem = {
      design: designOf({ x, y }, 'test'),
      family: families.binomial(),
      link: families.logit(),
      alpha: 0.01,
      l1Ratio: 0,
      fitIntercept: true,
    }
    expect(() => solveGlm(problem, { solver: { kind: 'sgd' } })).toThrow(/unknown solver 'sgd'/)
    expect(solveGlm(problem, { solver: { kind: 'coordinateDescent' } }).solver).toBe('coordinateDescent')
  })
})
