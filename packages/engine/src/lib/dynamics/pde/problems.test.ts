import { describe, expect, it } from 'vitest'
import { key, uniform } from '../../random/index.ts'
import { abs, add, mul, stack, sum, type Tensor, tensor, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { solveIvp } from '../ode/index.ts'
import { partialDerivative } from './operators.ts'
import {
  burgersProblem,
  convectionProblem,
  dampedOscillation,
  heatProblem,
  layerProblem,
  oscillatorProblem,
  type PdeProblem,
  poissonProblem,
} from './problems.ts'

/** How far the exact solution is from solving the equation, at points inside the domain. */
function residualOfSolution(problem: PdeProblem): number {
  const d = problem.domain.length
  const inside = add(mul(uniform(key(1), [5, d]), 0.8), 0.1)
  const x = add(
    mul(inside, tensor(problem.domain.map(([lo, hi]) => hi - lo))),
    tensor(problem.domain.map(([lo]) => lo)),
  ) as Tensor
  const u = (p: Value): Value => problem.solution(p)
  const first = problem.domain.map((_, i) => partialDerivative(u, i)(x))
  const second = problem.domain.map((_, i) => (problem.orders[i] === 2 ? partialDerivative(u, i, 2)(x) : zeros([5])))
  const curvature = stack(second, 1)
  const coefficients = Object.fromEntries(Object.entries(problem.coefficients).map(([name, v]) => [name, tensor(v)]))
  const r = problem.residual(
    { u: u(x), grad: stack(first, 1), second: curvature, laplacian: sum(curvature, 1) },
    x,
    coefficients,
  )
  return Math.max(...toFlat(abs(r)))
}

describe('named problems', () => {
  const problems: readonly [string, PdeProblem, number][] = [
    ['poisson', poissonProblem({ frequency: 2 }), 1e-9],
    ['poisson in two dimensions', poissonProblem({ dimensions: 2 }), 1e-9],
    ['heat', heatProblem({ nu: 0.2 }), 1e-9],
    ['burgers', burgersProblem({ nu: 0.05 }), 1e-5],
    ['layer', layerProblem({ epsilon: 0.1 }), 1e-8],
    ['convection', convectionProblem({ beta: 3 }), 1e-9],
    ['oscillator', oscillatorProblem({ initialVelocity: -2 }), 1e-9],
  ]

  for (const [name, problem, tolerance] of problems) {
    it(`${name}: the exact solution solves the equation`, () => {
      expect(residualOfSolution(problem)).toBeLessThan(tolerance)
    })

    it(`${name}: the conditions agree with the solution and with the lift, where the envelope vanishes`, () => {
      const known = problem.conditions()
      const near = (a: Value, b: Value, tolerance: number): void => {
        expect(Math.max(...toFlat(abs(add(a, mul(b, -1)))))).toBeLessThan(tolerance)
      }
      near(problem.solution(known.x), known.y, 1e-9)
      near(problem.lift(known.x), known.y, 1e-12)
      expect(Math.max(...toFlat(abs(problem.envelope(known.x))))).toBeLessThan(1e-12)
    })
  }

  it('the solution of the heat equation decays by the factor the diffusivity says', () => {
    const problem = heatProblem({ nu: 0.5 })
    const [start, later] = toFlat(
      problem.solution([
        [0.5, 0],
        [0.5, 1],
      ]),
    )
    expect((later ?? 0) / (start ?? 1)).toBeCloseTo(Math.exp(-0.5 * Math.PI * Math.PI), 12)
  })

  it('the boundary layer drops to 0 at the right end and follows u = x outside it', () => {
    const [middle, end] = toFlat(layerProblem({ epsilon: 0.01 }).solution([[0.5], [1]]))
    expect(middle).toBeCloseTo(0.5, 10)
    expect(end).toBeCloseTo(0, 12)
  })

  it('the oscillator agrees with a numerical integration under, critically and over damped', () => {
    for (const damping of [0.5, 4, 6]) {
      const times = [0.3, 1, 2.5]
      const solved = solveIvp(
        (_t, y) =>
          tensor([toFlat(y)[1] as number, -2 * damping * (toFlat(y)[1] as number) - 16 * (toFlat(y)[0] as number)]),
        [0, 2.5],
        [1, -2],
        { rtol: 1e-11, atol: 1e-13, tEval: times },
      )
      const exact = toFlat(dampedOscillation(times, { frequency: 4, damping, initialValue: 1, initialVelocity: -2 }))
      for (const [i, v] of exact.entries()) expect(toFlat(solved.ys[i] as Tensor)[0]).toBeCloseTo(v, 8)
    }
    expect(() => dampedOscillation(0, { frequency: 0, damping: 0, initialValue: 1, initialVelocity: 0 })).toThrow(
      /frequency/,
    )
  })

  it('the oscillator knows its starting velocity, and the lift and envelope meet it', () => {
    const problem = oscillatorProblem({ initialValue: 2, initialVelocity: -3 })
    const known = problem.slopes?.()
    expect(toFlat(known?.y as Tensor)).toEqual([-3])
    expect(known?.scale).toBe(1 / 16)
    const at = known?.x as Tensor
    expect(toFlat(partialDerivative((p: Value) => problem.solution(p), 0)(at))[0]).toBeCloseTo(-3, 10)
    expect(toFlat(partialDerivative(problem.lift, 0)(at))).toEqual([-3])
    expect(toFlat(partialDerivative(problem.envelope, 0)(at))).toEqual([0])
  })

  it('refuses coefficients that are not positive', () => {
    expect(() => heatProblem({ nu: 0 })).toThrow(/nu must be positive/)
    expect(() => layerProblem({ epsilon: -1 })).toThrow(/epsilon/)
  })
})
