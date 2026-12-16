// Compiled gradients: the replay is the ordinary gradient to the bit, and each safeguard is taken: a value read while
// recording (also when the error is caught), the comparison at a second point and every so often, a failed parameter
// check, a result that is not finite, another structure or shape, and another transform around the call.
import { describe, expect, it } from 'vitest'
import { multivariateNormal, normal, triangular, truncatedNormal, uniform } from '../dists/index.ts'
import {
  type Aval,
  add,
  arange,
  bind1,
  configureArena,
  definePrimitive,
  div,
  exp,
  eye,
  full,
  greater,
  item,
  log,
  matmul,
  mul,
  ones,
  primalOf,
  square,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { compileValueAndGrad } from './compile.ts'
import { grad, valueAndGrad } from './transforms.ts'

interface Params {
  readonly w: Value
  readonly b: Value
}

const X = tensor([
  [1, 2, 0.5],
  [0.3, -1, 2],
])
const model = ({ w, b }: Params): Value => {
  const eta = add(matmul(X, w), b)
  return sum(add(where(tensor([true, false]), eta, mul(eta, 2)), div(square(exp(b)), 3)))
}
const at = (i: number): Params => ({
  w: tensor([Math.sin(i), Math.cos(2 * i), 0.1 * i]),
  b: tensor(0.3 * Math.sin(3 * i)),
})

// Every number of a result, so that two results can be compared to the bit (`toEqual` tells -0 from 0).
const numbers = (r: { readonly value: Value; readonly grad: unknown }): number[][] => {
  const g = r.grad as Value | Params
  const leaves = 'w' in g ? [g.b, g.w] : [g]
  return [r.value, ...leaves].map((v) => toFlat(v))
}

describe('compileValueAndGrad', () => {
  it('replays the ordinary value and gradient to the bit, also under a poisoned arena', () => {
    for (const poison of [false, true]) {
      const before = configureArena({ poison })
      try {
        const compiled = compileValueAndGrad(model)
        const plain = valueAndGrad(model)
        for (let i = 0; i < 40; i++) expect(numbers(compiled(at(i)))).toEqual(numbers(plain(at(i))))
        expect(compiled.report()).toMatchObject({ state: 'compiled', refusal: null, replayed: 39, ordinary: 1 })
        expect(compiled.report().operations).toBeGreaterThan(5)
      } finally {
        configureArena(before)
      }
    }
  })

  it('refuses when a value is read while recording, also when the error is caught', () => {
    const reads: ((x: Value) => Value)[] = [
      (x) => mul(sum(x), item(sum(primalOf(x))) > 0 ? 1 : 2),
      (x) => {
        let k = 2
        try {
          k = item(sum(primalOf(x)))
        } catch {
          // A path taken on the error is a path taken on the values.
        }
        return mul(sum(x), k)
      },
    ]
    for (const f of reads) {
      const compiled = compileValueAndGrad(f)
      const plain = valueAndGrad(f)
      for (const x of [tensor([1, 2]), tensor([-3, 1]), tensor([4, 4])]) {
        expect(numbers(compiled(x))).toEqual(numbers(plain(x)))
      }
      expect(compiled.report()).toMatchObject({ state: 'refused', replayed: 0 })
      expect(compiled.report().refusal).toContain('read')
    }
  })

  it('refuses a recording that differs from the ordinary gradient at a second point', () => {
    let calls = 0
    // The factor changes at the third run of the function, which is the ordinary one at the second point.
    const compiled = compileValueAndGrad((x: Value) => mul(sum(x), ++calls < 3 ? 1 : 2))
    compiled(tensor([1, 2]))
    expect(compiled.report()).toMatchObject({ state: 'refused', refusal: expect.stringContaining('differs') })
    expect(toFlat(compiled(tensor([1, 2])).grad as Value)).toEqual([2, 2])
  })

  it('compares again every so often, and drops a recording that no longer agrees', () => {
    let scale = 1
    const compiled = compileValueAndGrad((x: Value) => mul(sum(x), scale), { checkEvery: 3 })
    const gradient = (): number[] => toFlat(compiled(tensor([1, 2])).grad as Value)
    gradient()
    scale = 5
    // What a function reads besides its argument is fixed by the recording until the next comparison.
    expect([gradient(), gradient(), gradient()]).toEqual([
      [1, 1],
      [1, 1],
      [1, 1],
    ])
    expect(gradient()).toEqual([5, 5])
    expect(compiled.report()).toMatchObject({ state: 'refused', replayed: 3 })
    expect(gradient()).toEqual([5, 5])
  })

  it('computes a call the ordinary way when a parameter check fails, and keeps the recording', () => {
    const f = (s: Value): Value => sum(normal(0, s).logProb(tensor(1)))
    const compiled = compileValueAndGrad(f)
    compiled(tensor(1))
    expect(() => valueAndGrad(f)(tensor(-1))).toThrow('normal: scale must be positive')
    expect(() => compiled(tensor(-1))).toThrow('normal: scale must be positive')
    expect(numbers(compiled(tensor(2)))).toEqual(numbers(valueAndGrad(f)(tensor(2))))
    expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 1 })
  })

  it('records the checks that relate two parameters, with the ordinary errors', () => {
    const families: readonly [(x: Value) => Value, number, number, string][] = [
      [(x) => truncatedNormal(0, 1, x, 1).logProb(tensor(0.5)), -1, 2, 'truncatedNormal: low must be below high'],
      [(x) => uniform(x, 3).logProb(tensor(2)), 0, 4, 'uniform: low must be below high'],
      [(x) => triangular(0, x, 1).logProb(tensor(0.5)), 0.2, 2, 'triangular: mode must lie between low and high'],
    ]
    for (const [density, good, bad, message] of families) {
      const f = (x: Value): Value => sum(density(x))
      const compiled = compileValueAndGrad(f)
      compiled(tensor(good))
      expect(() => valueAndGrad(f)(tensor(bad))).toThrow(message)
      expect(() => compiled(tensor(bad))).toThrow(message)
      expect(numbers(compiled(tensor(good)))).toEqual(numbers(valueAndGrad(f)(tensor(good))))
      expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 1 })
    }
  })

  it('records the symmetry check of a covariance that depends on the argument', () => {
    // Symmetric while x is at most 10, then one entry above the diagonal.
    const above = tensor([
      [0, 1],
      [0, 0],
    ])
    const f = (x: Value): Value => {
      const covariance = add(mul(eye(2), add(square(x), 1)), mul(where(greater(x, 10), 1, 0), above))
      return sum(multivariateNormal(tensor([0, 0]), { covariance }).logProb(tensor([1, -1])))
    }
    const compiled = compileValueAndGrad(f)
    compiled(tensor(1))
    for (const x of [2, 3]) expect(numbers(compiled(tensor(x)))).toEqual(numbers(valueAndGrad(f)(tensor(x))))
    expect(compiled.report()).toMatchObject({ state: 'compiled', refusal: null, replayed: 2 })
    expect(() => compiled(tensor(11))).toThrow('multivariateNormal: covariance must be symmetric')
  })

  it('computes a call the ordinary way when the result is not finite, and keeps the recording', () => {
    const f = (x: Value): Value => sum(log(x))
    const compiled = compileValueAndGrad(f)
    compiled(tensor([1, 2]))
    for (const x of [tensor([-1, 2]), tensor([0, 2]), tensor([Number.NaN, 2])]) {
      expect(numbers(compiled(x))).toEqual(numbers(valueAndGrad(f)(x)))
    }
    expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 0, ordinary: 4 })
  })

  it('stays unverified until a recording has agreed away from where it was made', () => {
    const f = (x: Value): Value => sum(log(x))
    const compiled = compileValueAndGrad(f)
    // The second point of this one leaves the domain, so there is nothing to compare with.
    compiled(tensor([0.01, 0.01]))
    expect(compiled.report().state).toBe('unverified')
    compiled(tensor([0.01, 0.01]))
    expect(compiled.report().state).toBe('unverified')
    compiled(tensor([2, 3]))
    expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 0 })
    compiled(tensor([4, 5]))
    expect(compiled.report().replayed).toBe(1)
  })

  it('computes another shape, and a call inside another transform, the ordinary way', () => {
    const f = (x: Value): Value => sum(mul(x, x))
    const compiled = compileValueAndGrad(f)
    compiled(tensor([1, 2]))
    expect(toFlat(compiled(ones([3])).grad as Value)).toEqual([2, 2, 2])
    const nested = grad((x: Value) => sum(square(compiled(x).grad as Value)))
    expect(toFlat(nested(tensor([1, 2])) as Value)).toEqual([8, 16])
    expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 0 })
  })

  it('runs fixed-shape loops, and hands out results that the next call does not write over', () => {
    const compiled = compileValueAndGrad(model)
    compiled(at(0))
    const report = compiled.report()
    expect(report.loops).toBeGreaterThan(0)
    expect(report.loops).toBeLessThanOrEqual(report.operations)
    const first = compiled(at(1))
    const kept = numbers(first)
    compiled(at(2))
    expect(numbers(first)).toEqual(kept)
  })

  it('leaves a loop out where it does not give what the kernel gives', () => {
    const wrong = definePrimitive<null>({
      name: 'twice',
      abstractEval: ([x]) => [x as Aval],
      impl: ([x]) => [mul(x as Tensor, 2) as Tensor],
      vjp: ([g]) => [g === null ? null : mul(g as Value, 2)],
      fixed: () => (xs) => [xs[0] as Tensor],
    })
    const compiled = compileValueAndGrad((x: Value) => sum(bind1(wrong, [x], null)))
    compiled(tensor([1, 2]))
    expect(item(compiled(tensor([3, 4])).value)).toBe(14)
    expect(compiled.report()).toMatchObject({ state: 'compiled', replayed: 1 })
  })

  it('computes a call made from inside its own replay the ordinary way', () => {
    let inside: (() => void) | undefined
    const calls = definePrimitive<null>({
      name: 'calls',
      abstractEval: ([x]) => [x as Aval],
      impl: ([x]) => {
        const run = inside
        inside = undefined
        run?.()
        return [x as Tensor]
      },
      vjp: ([g]) => [g ?? null],
    })
    const f = (x: Value): Value => sum(mul(bind1(calls, [mul(x, x)], null), 3))
    const compiled = compileValueAndGrad(f)
    compiled(tensor([1, 2]))
    let nested: number[][] = []
    inside = () => {
      nested = numbers(compiled(tensor([5, 6])))
    }
    const outer = numbers(compiled(tensor([3, 4])))
    expect(outer).toEqual(numbers(valueAndGrad(f)(tensor([3, 4]))))
    expect(nested).toEqual(numbers(valueAndGrad(f)(tensor([5, 6]))))
  })

  it('hands out a gradient of its own each call, also one that is the same at every point', () => {
    // Too large for a fixed-shape loop, so no step keeps storage of its own.
    const c = arange(2000)
    const compiled = compileValueAndGrad((x: Value) => sum(mul(x, c)))
    for (const v of [1, 2, 3]) compiled(full([2000], v))
    const first = compiled(full([2000], 4)).grad as Tensor
    ;(first.data as Float64Array)[0] = -999
    expect(compiled.report()).toMatchObject({ state: 'compiled', loops: 0 })
    expect(item(sum(compiled(full([2000], 5)).grad as Tensor))).toBe(item(sum(c)))
  })

  it('refuses a bad checkEvery', () => {
    expect(() => compileValueAndGrad((x: Value) => sum(x), { checkEvery: 0 })).toThrow('checkEvery')
  })
})
