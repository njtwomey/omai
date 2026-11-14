import { describe, expect, it } from 'vitest'
import { isOmaiError } from '../base/index.ts'
import { add, mul, sin, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { checkpoint } from './custom.ts'
import { grad, hessian, jacfwd, jvp, vjp } from './transforms.ts'
import { vmap } from './vmap.ts'

function escaped(run: () => unknown): void {
  let caught: unknown
  try {
    run()
  } catch (e) {
    caught = e
  }
  expect(isOmaiError(caught, 'not-differentiable')).toBe(true)
  expect((caught as Error).message).toMatch(/escaped|finished/)
}

describe('a value used after the transform that made it has finished', () => {
  it('the review reproduction: a tracer leaked from a grad and used in the next grad is an error', () => {
    let leaked: Value | undefined
    grad((x: Value) => {
      leaked = x
      return sum(x)
    })(tensor([1, 2]))
    escaped(() => grad((y: Value) => sum(mul(y, leaked as Value)))(tensor([3, 4])))
  })

  it('is an error outside any transform, and for each kind of transform', () => {
    const leaks: Value[] = []
    grad((x: Value) => {
      leaks.push(x)
      return sum(x)
    })(tensor([1]))
    jvp(
      (x: Value) => {
        leaks.push(x)
        return x
      },
      tensor([1]),
      tensor([1]),
    )
    vmap((x: Value) => {
      leaks.push(x)
      return x
    })(tensor([[1], [2]]))
    expect(leaks).toHaveLength(3)
    for (const leak of leaks) escaped(() => add(leak, 1))
  })

  it('is an error after an exception inside the transform', () => {
    let leaked: Value | undefined
    expect(() =>
      grad((x: Value) => {
        leaked = x
        throw new Error('boom')
      })(tensor([1])),
    ).toThrow('boom')
    escaped(() => mul(leaked as Value, 2))
  })

  it('names the primitive', () => {
    let leaked: Value | undefined
    grad((x: Value) => {
      leaked = x
      return sum(x)
    })(tensor([1]))
    let caught: unknown
    try {
      sin(leaked as Value)
    } catch (e) {
      caught = e
    }
    expect((caught as Error).message).toContain('sin')
  })

  it('does not disturb the legitimate uses', () => {
    // an outer transform's value used inside an inner one (perturbation confusion)
    const outer = grad((x: Value) => mul(x, grad((y: Value) => add(x, y))(tensor(1))))(tensor(5))
    expect(toArray(outer)).toBeCloseTo(1)
    // a pullback called later, twice, and inside another transform
    const { pullback } = vjp((v: Value) => mul(v, v), tensor([1, 2]))
    expect(toArray(pullback(tensor([1, 1])))).toEqual([2, 4])
    expect(toArray(pullback(tensor([1, 0])))).toEqual([2, 0])
    expect(toArray(jvp(pullback, tensor([1, 1]), tensor([1, 2])).tangent)).toEqual([2, 8])
    // second and third derivatives, Hessians, nested forward and reverse
    expect(toArray(hessian((v: Value) => sum(mul(mul(v, v), v)))(tensor([1, 2])))).toEqual([
      [6, 0],
      [0, 12],
    ])
    expect(toFlat(jacfwd((v: Value) => grad((u: Value) => sum(sin(u)))(v))(tensor([1])))[0]).toBeCloseTo(
      -Math.sin(1),
      12,
    )
    // levels are reused by the next transform without trouble
    for (let i = 0; i < 3; i++)
      expect(toArray(grad((x: Value) => sum(mul(x, x)))(tensor([i + 1])))).toEqual([2 * (i + 1)])
    // a checkpoint inside a transform
    expect(toArray(grad((x: Value) => sum(checkpoint((v) => mul(v, v))(x)))(tensor([3])))).toEqual([6])
  })
})
