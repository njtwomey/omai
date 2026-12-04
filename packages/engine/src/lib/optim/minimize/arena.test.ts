// The optimisers differentiate through grad, valueAndGrad, hessian and hvp, which run inside the arena of small tensors. Every
// state of a run and its whole tape are the same bits with the arena on and with it off (the pins of the quasi-Newton, Newton
// and gradient files hold in both modes too).

import { describe, expect, it } from 'vitest'
import { withArena } from '../../../testing/arena.ts'
import { hashOf, tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { add, full, mul, slice, square, sub, sum, type Value } from '../../tensor/index.ts'
import type { Algorithm } from '../../trace/index.ts'
import { newtonAlgorithm, newtonCgAlgorithm } from './newton.ts'
import { bfgsAlgorithm, lbfgs, lbfgsAlgorithm } from './quasi-newton.ts'
import { exactHessian, trustRegionAlgorithm } from './trust-region.ts'

const n = 20
const rosenbrock = (x: Value): Value => {
  const next = slice(x, [1], [n])
  const here = slice(x, [0], [n - 1])
  return sum(add(mul(100, square(sub(next, square(here)))), square(sub(1, here))))
}
const x0 = full([n], -1.2)

const cases: Record<string, () => Algorithm<unknown>> = {
  'L-BFGS': () => lbfgsAlgorithm(rosenbrock, x0, { maxIterations: 40 }) as Algorithm<unknown>,
  BFGS: () => bfgsAlgorithm(rosenbrock, x0, { maxIterations: 40 }) as Algorithm<unknown>,
  Newton: () => newtonAlgorithm(rosenbrock, x0, { maxIterations: 8 }) as Algorithm<unknown>,
  'Newton-CG': () => newtonCgAlgorithm(rosenbrock, x0, { maxIterations: 8 }) as Algorithm<unknown>,
}

describe('the optimisers are bit-identical with and without the arena', () => {
  it.each(Object.keys(cases))('%s: the state of every step and the tape', (name) => {
    const make = cases[name] as () => Algorithm<unknown>
    const on = withArena(true, () => [trajectoryPin(make(), 30), tapePin(make(), 30)])
    const off = withArena(false, () => [trajectoryPin(make(), 30), tapePin(make(), 30)])
    expect(on).toEqual(off)
    expect(String(on[0])).toMatch(/^\d+ /)
  })

  it('the result of lbfgs: the solution, the gradient and the counts', () => {
    const result = () => {
      const r = lbfgs(rosenbrock, x0, { maxIterations: 60 })
      return hashOf(JSON.stringify([r.x, r.fun, r.grad, r.gradNorm, r.steps, r.nfev, r.ngev, r.status, r.message]))
    }
    expect(withArena(true, result)).toBe(withArena(false, result))
  })

  it('a trust-region run, with the Hessian as products (hvp) and as a matrix (hessian), is the same', () => {
    for (const form of ['products', 'dense'] as const) {
      const make = (): Algorithm<unknown> =>
        trustRegionAlgorithm(rosenbrock, x0, exactHessian(form), { maxIterations: 6 }) as Algorithm<unknown>
      const on = withArena(true, () => [trajectoryPin(make(), 20), tapePin(make(), 20)])
      expect(on).toEqual(withArena(false, () => [trajectoryPin(make(), 20), tapePin(make(), 20)]))
    }
  })
})
