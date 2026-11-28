import { describe, expect, it } from 'vitest'
import { grad, jvp } from '../../autodiff/index.ts'
import { add, exp, mul, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { special, specialPair } from './_elementwise.ts'
import { betaincDa, betaincDab, betaincDb } from './_partials.ts'
import { betainc } from './incomplete.ts'

const bits = (v: Value): string => JSON.stringify(toFlat(v))

describe('special: only the partials a derivative is taken in are computed', () => {
  // f(x, y) = x exp(y), with partials that count their calls.
  const calls = { x: 0, y: 0 }
  const f = special('countedProduct', (x, y) => x * Math.exp(y), [
    ([, y]) => {
      calls.x++
      return exp(y as Value)
    },
    (_, out) => {
      calls.y++
      return out
    },
  ])
  const reset = (): void => {
    calls.x = 0
    calls.y = 0
  }

  it('reverse mode in one argument evaluates that partial alone', () => {
    reset()
    const gy = grad((y: Value) => sum(f(tensor([1, 2]), y)))(tensor([0.5, -1])) as Value
    expect(calls).toEqual({ x: 0, y: 1 })
    expect(toFlat(gy)).toEqual([Math.exp(0.5), 2 * Math.exp(-1)])
    reset()
    grad((x: Value) => sum(f(x, tensor([0.5, -1]))))(tensor([1, 2]))
    expect(calls).toEqual({ x: 1, y: 0 })
    reset()
    grad((p: Value[]) => sum(f(p[0] as Value, p[1] as Value)))([tensor([1, 2]), tensor([0.5, -1])])
    expect(calls).toEqual({ x: 1, y: 1 })
  })

  it('forward mode evaluates the partials of the arguments that carry a tangent', () => {
    reset()
    const r = jvp((y: Value) => f(tensor(3), y), tensor(0.25), tensor(1))
    expect(calls).toEqual({ x: 0, y: 1 })
    expect(toFlat(r.tangent)).toEqual([3 * Math.exp(0.25)])
  })

  it('a function giving its partials together is told which are wanted, in either mode', () => {
    const seen: boolean[][] = []
    const g = special(
      'jointProduct',
      (x, y) => x * Math.exp(y),
      ([x, y], out, needs) => {
        seen.push([...needs])
        return [needs[0] === true ? exp(y as Value) : null, needs[1] === true ? mul(out, add(x as Value, 0)) : null]
      },
    )
    grad((y: Value) => g(2, y))(tensor(0.5))
    grad((p: Value[]) => g(p[0] as Value, p[1] as Value))([tensor(2), tensor(0.5)])
    jvp((x: Value) => g(x, 0.5), tensor(2), tensor(1))
    expect(seen).toEqual([
      [false, true],
      [true, true],
      [true, false],
    ])
  })
})

describe('specialPair: two outputs from one computation', () => {
  const a = tensor([0.4, 2.5, 7, 30])
  const b = tensor([3.5, 0.6, 2, 5])
  const x = tensor([0.05, 0.5, 0.77, 0.95])

  it('gives the shape derivatives of the incomplete beta function bit for bit as the single primitives do', () => {
    const [da, db] = betaincDab(a, b, x)
    expect(bits(da)).toBe(bits(betaincDa(a, b, x)))
    expect(bits(db)).toBe(bits(betaincDb(a, b, x)))
  })

  it('differentiates each output to the values of the single primitives (finite differences of the pair)', () => {
    for (const k of [0, 1] as const) {
      const single = k === 0 ? betaincDa : betaincDb
      for (const i of [0, 1, 2]) {
        const args = [a, b, x]
        const pick = (u: Value): Value[] => args.map((v, j) => (j === i ? u : v))
        const pair = grad((u: Value) => sum((betaincDab(...pick(u)) as readonly Value[])[k] as Value))(args[i] as Value)
        const one = grad((u: Value) => sum(single(...pick(u))))(args[i] as Value)
        expect(bits(pair as Value)).toBe(bits(one as Value))
        const tPair = jvp(
          (u: Value) => (betaincDab(...pick(u)) as readonly Value[])[k] as Value,
          args[i] as Value,
          tensor([1, 1, 1, 1]),
        )
        const tOne = jvp((u: Value) => single(...pick(u)), args[i] as Value, tensor([1, 1, 1, 1]))
        expect(bits(tPair.tangent)).toBe(bits(tOne.tangent))
      }
    }
  })

  it('makes the gradient of betainc in both shapes the same as each alone, from one continued fraction', () => {
    const both = grad((p: Value[]) => sum(betainc(p[0] as Value, p[1] as Value, x)))([a, b]) as Value[]
    const inA = grad((u: Value) => sum(betainc(u, b, x)))(a) as Value
    const inB = grad((u: Value) => sum(betainc(a, u, x)))(b) as Value
    expect(bits(both[0] as Value)).toBe(bits(inA))
    expect(bits(both[1] as Value)).toBe(bits(inB))
  })

  it('differentiates a pair by finite differences in the arguments asked for, with either cotangent alone or both', () => {
    // (x y, x + y): d/dx = (y, 1), d/dy = (x, 1).
    const evaluations: number[] = []
    const pair = specialPair('productAndSum', (u, v) => {
      evaluations.push(u)
      return [u * v, u + v]
    })
    const first = grad((u: Value) => sum((pair(u, 3) as readonly Value[])[0] as Value))(tensor(2)) as Value
    expect(Math.abs((toFlat(first)[0] ?? 0) - 3)).toBeLessThan(1e-8)
    const both = grad((u: Value) => sum(add(...(pair(u, 3) as [Value, Value]))))(tensor(2)) as Value
    expect(Math.abs((toFlat(both)[0] ?? 0) - 4)).toBeLessThan(1e-8)
    evaluations.length = 0
    // In y alone: the forward pass and the two shifted evaluations in y, none shifted in x.
    grad((v: Value) => sum((pair(2, v) as readonly Value[])[1] as Value))(tensor(3))
    expect(evaluations).toEqual([2, 2, 2])
  })

  it('broadcasts its arguments and keeps the shapes of the cotangents', () => {
    const [da] = betaincDab(2.5, b, x)
    expect(da.shape).toEqual([4])
    const g = grad((s: Value) => sum(add(...(betaincDab(s, b, x) as [Value, Value]))))(tensor(2.5)) as Value
    expect(g.shape).toEqual([])
  })
})
