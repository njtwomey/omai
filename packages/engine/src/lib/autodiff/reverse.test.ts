import { describe, expect, it } from 'vitest'
import { expectClose } from '../../testing/close.ts'
import {
  add,
  arctan2,
  bind,
  bind1,
  cast,
  cos,
  definePrimitive,
  div,
  exp,
  eye,
  greater,
  linspace,
  log,
  log1p,
  matmul,
  maximum,
  mean,
  minimum,
  mod,
  mul,
  neg,
  pow,
  reshape,
  sigmoid,
  sin,
  sliceAxis,
  softplus,
  square,
  sub,
  sum,
  tanh,
  tensor,
  toArray,
  toFlat,
  transpose,
  treeFlatten,
  type Value,
} from '../tensor/index.ts'
import { numericalGradient } from './check.ts'
import { checkpoint, customJvp, customVjp } from './custom.ts'
import { backward, pullbackOf, type ReverseValue, reverseTrace } from './reverse.ts'
import { grad, hessian, jacrev, jvp, valueAndGrad, vjp } from './transforms.ts'
import { vmap } from './vmap.ts'

// Reverse mode tells a rule which inputs need a cotangent: the rules of the binary operations and of matmul skip the
// rest, and the gradient of the others is exactly what it was when both were computed.
const A = tensor([
  [0.5, 1.5, 2],
  [3, 0.25, 1],
])
const B = tensor([
  [1.25, 2, 0.75],
  [1, 3, 0.5],
])
const ROW = tensor([1.5, 0.5, 2])
const M = tensor([
  [1, 2],
  [3, 4],
  [5, 6],
])

const OPS: readonly (readonly [string, (x: Value, y: Value) => Value, Value, Value])[] = [
  ['add', add, A, B],
  ['sub', sub, A, B],
  ['mul', mul, A, B],
  ['div', div, A, B],
  ['pow', pow, A, B],
  ['maximum', maximum, A, B],
  ['minimum', minimum, A, B],
  ['mod', mod, A, B],
  ['arctan2', arctan2, A, B],
  ['mul broadcast', mul, A, ROW],
  ['div broadcast', div, ROW, A],
  ['matmul', matmul, A, M],
]

describe('reverse mode passes `needs` to vjp rules', () => {
  it.each(OPS)('%s: the gradient with respect to one operand is the same bits as with both', (_name, op, x, y) => {
    const f = (p: { a: Value; b: Value }): Value => sum(mul(op(p.a, p.b), op(p.a, p.b)))
    const both = valueAndGrad(f)({ a: x, b: y }).grad
    const onlyA = grad((a: Value) => f({ a, b: y }))(x)
    const onlyB = grad((b: Value) => f({ a: x, b }))(y)
    expect(toArray(onlyA)).toEqual(toArray(both.a))
    expect(toArray(onlyB)).toEqual(toArray(both.b))
    // second order, through the same rules
    const d2 = grad((a: Value) => sum(grad((u: Value) => f({ a: u, b: y }))(a)))(x)
    const d2Both = grad((a: Value) => sum(valueAndGrad(f)({ a, b: y }).grad.a))(x)
    expect(toArray(d2)).toEqual(toArray(d2Both))
  })

  it('hands the rule `needs`: false for a constant operand, true for a tracked one, and every input of other uses', () => {
    const seen: (readonly boolean[] | undefined)[] = []
    const probe = definePrimitive<null>({
      name: 'probe',
      abstractEval: ([a]) => [a as never],
      impl: ([a, b]) => [mul(a as never, b as never) as never],
      vjp: (gs, xs, _p, _o, needs) => {
        seen.push(needs)
        return [mul(gs[0] as Value, xs[1] as Value), mul(gs[0] as Value, xs[0] as Value)]
      },
    })
    const f = (x: Value, c: Value): Value => sum(bind1(probe, [x, c], null))
    expect(toArray(grad((x: Value) => f(x, tensor([2, 3])))(tensor([1, 1])))).toEqual([2, 3])
    expect(seen.at(-1)).toEqual([true, false])
    grad((c: Value) => f(tensor([1, 1]), c))(tensor([2, 3]))
    expect(seen.at(-1)).toEqual([false, true])
    valueAndGrad((p: { x: Value; c: Value }) => f(p.x, p.c))({ x: tensor([1, 1]), c: tensor([2, 3]) })
    expect(seen.at(-1)).toEqual([true, true])
  })
})

// Programs for the reverse sweep: a primitive with two results, a chain with many consumers of its leaves, a small network, and
// the rules given by their vjp or their jvp.
const sincosPrimitive = definePrimitive<null>({
  name: 'sincos_test',
  abstractEval: ([a]) => [a as never, a as never],
  impl: ([a]) => [sin(a as Value) as never, cos(a as Value) as never],
  vjp: ([gs, gc], [a]) => {
    const x = a as Value
    const fromSin = gs === null ? null : mul(gs as Value, cos(x))
    const fromCos = gc === null ? null : neg(mul(gc as Value, sin(x)))
    if (fromSin === null) return [fromCos]
    return [fromCos === null ? fromSin : add(fromSin, fromCos)]
  },
})

function scalarChain(p: { a: Value; b: Value }): Value {
  let y = mul(p.a, p.b)
  for (let i = 0; i < 6; i++) {
    const u = add(sin(y), mul(cos(p.a), 0.5))
    const v = div(exp(mul(p.b, 0.1)), add(1, square(u)))
    y = sub(mul(u, v), mul(tanh(p.a), log(add(2, mul(p.b, p.b)))))
  }
  return add(y, pow(p.a, 3))
}

function mlpLoss(p: { w1: Value; b1: Value; w2: Value; b2: Value }): Value {
  const X = reshape(sin(linspace(0, 6, 18)), [6, 3])
  const Y = reshape(cos(linspace(0, 4, 12)), [6, 2])
  const hidden = tanh(add(matmul(X, p.w1), p.b1))
  return mean(square(sub(add(matmul(hidden, p.w2), p.b2), Y)))
}

function logisticLoss(w: Value): Value {
  const X = reshape(sin(linspace(0, 9, 36)), [12, 3])
  const y = cast(greater(matmul(X, tensor([1, -2, 0.5])), 0), 'float64')
  const eta = matmul(X, w)
  return sub(sum(softplus(eta)), sum(mul(y, eta)))
}

const smooth = (x: Value): Value => sum(mul(sin(x), exp(mul(x, 0.3))))
const curve = (x: Value): Value => tanh(mul(x, exp(mul(sin(x), 0.3))))
const softplusVjp = customVjp({
  name: 'softplus_vjp_test',
  forward: (x) => log1p(exp(x)),
  vjp: (g, [x]) => [mul(g, sigmoid(x as Value))],
})
const softplusJvp = customJvp({
  name: 'softplus_jvp_test',
  forward: (x) => log1p(exp(x)),
  jvp: ([x], [t]) => (t === null || t === undefined ? null : mul(t, sigmoid(x as Value))),
})
const block = (x: Value): Value => mul(sin(x), add(x, cos(x)))

const POINT = linspace(-1.5, 1.25, 6)
const MLP_PARAMS = {
  w1: reshape(cos(linspace(0, 3, 12)), [3, 4]),
  b1: linspace(-0.2, 0.2, 4),
  w2: reshape(sin(linspace(1, 4, 8)), [4, 2]),
  b2: linspace(0.1, -0.1, 2),
}

const flat = (v: unknown): number[] => {
  const { leaves } = treeFlatten(v)
  return leaves.flatMap((l) => toFlat(l as Value))
}

// Each value written as JavaScript reads it back exactly, with the sign of a zero kept.
const exact = (xs: readonly number[]): string[] => xs.map((x) => (Object.is(x, -0) ? '-0' : String(x)))

const xs = toFlat(POINT)
/** The diagonal matrix with these entries. */
const diag = (values: readonly number[]): Value => mul(eye(values.length), tensor(values))
const sigma = (v: number): number => 1 / (1 + Math.exp(-v))
const softplus1 = (v: number): number => Math.log1p(Math.exp(v))
/** The derivative of `smooth` (a sum of sin(x) exp(0.3 x)) entry by entry, and its second derivative. */
const smoothD1 = (v: number): number => Math.exp(0.3 * v) * (Math.cos(v) + 0.3 * Math.sin(v))
const smoothD2 = (v: number): number => Math.exp(0.3 * v) * (0.6 * Math.cos(v) - 0.91 * Math.sin(v))

/**
 * The reverse sweep visits the nodes in one depth-first order and adds the cotangents of a value in the order its consumers
 * come in that sweep. Whatever the order, the gradient must be the derivative: each case below is a program with several
 * consumers of a value (or a nested, custom, checkpointed or multi-result rule) whose gradient has a closed form or a finite
 * difference to be compared with.
 */
describe('the reverse sweep gives the derivative where a value has several consumers', () => {
  it('many consumers of two leaves: the gradient of a chain agrees with finite differences', () => {
    const f = (v: Value): Value => scalarChain({ a: sliceAxis(v, 0, 0, 1), b: sliceAxis(v, 0, 1, 2) })
    const point = tensor([0.7, -1.3])
    expectClose(flat(grad(scalarChain)({ a: tensor(0.7), b: tensor(-1.3) })), numericalGradient(f, point), 1e-6)
  })

  it('three consumers of one value add up exactly, whatever the order (3 x + 5 x - 8 x has the gradient 0)', () => {
    expect(toFlat(grad((x: Value) => add(add(mul(x, 3), mul(x, 5)), mul(x, -8)))(tensor(2)))).toEqual([0])
    expect(toFlat(grad((x: Value) => add(add(mul(x, 0.5), mul(x, 0.25)), mul(x, 0.25)))(tensor(2)))).toEqual([1])
  })

  it('a small MLP agrees with finite differences in every parameter', () => {
    const got = grad(mlpLoss)(MLP_PARAMS)
    for (const name of ['w1', 'b1', 'w2', 'b2'] as const) {
      const f = (leaf: Value): Value => mlpLoss({ ...MLP_PARAMS, [name]: leaf })
      expectClose(got[name] as Value, numericalGradient(f, MLP_PARAMS[name]), 1e-6)
    }
  })

  it('a logistic GLM has the gradient X^T (sigmoid(X w) - y)', () => {
    const X = reshape(sin(linspace(0, 9, 36)), [12, 3])
    const y = cast(greater(matmul(X, tensor([1, -2, 0.5])), 0), 'float64')
    const w = tensor([0.3, -0.4, 0.1])
    expectClose(grad(logisticLoss)(w), matmul(transpose(X), sub(sigmoid(matmul(X, w)), y)), 1e-12)
  })

  it('nested grad, and the Hessian by forward over reverse and by reverse over reverse, have the second derivative', () => {
    const weight = toFlat(linspace(1, 2, 6))
    expectClose(
      grad((x: Value) => sum(mul(grad(smooth)(x), linspace(1, 2, 6))))(POINT),
      xs.map((v, i) => smoothD2(v) * (weight[i] as number)),
      1e-12,
    )
    const want = diag(xs.map(smoothD2))
    expectClose(hessian(smooth)(POINT), want, 1e-12)
    expectClose(hessian(smooth, { mode: 'reverse' })(POINT), want, 1e-12)
  })

  it('a Jacobian taken by pullbacks inside a gradient agrees with finite differences', () => {
    const squared = (x: Value): Value => sum(square(jacrev(curve)(x)))
    expectClose(grad(squared)(POINT), numericalGradient(squared, POINT), 1e-5)
  })

  it('per-example gradients by vmap of grad are the derivative of each row', () => {
    const rows = reshape(linspace(-1, 1, 12), [4, 3])
    expectClose(vmap(grad(smooth))(rows), tensor(toFlat(rows).map(smoothD1)), 1e-12)
  })

  it('checkpointing, saving nothing or everything, gives the gradient of the plain program', () => {
    const plain = grad((x: Value) => sum(block(mul(x, x))))(POINT)
    expectClose(grad((x: Value) => sum(checkpoint(block)(mul(x, x))))(POINT), plain, 1e-12)
    expectClose(grad((x: Value) => sum(checkpoint(block, { policy: 'everything' })(mul(x, x))))(POINT), plain, 1e-12)
  })

  it('a rule given only its vjp, or only its jvp, differentiates in both directions', () => {
    // d/dx [softplus(x) x] = sigmoid(x) x + softplus(x)
    const want = xs.map((v) => sigma(v) * v + softplus1(v))
    expectClose(grad((x: Value) => sum(mul(softplusVjp(x), x)))(POINT), want, 1e-12)
    expectClose(grad((x: Value) => sum(mul(softplusJvp(x), x)))(POINT), want, 1e-12)
    // d/dt softplus(x^2) = sigmoid(x^2) 2 x t
    const t = toFlat(linspace(1, -1, 6))
    expectClose(
      jvp((x: Value) => softplusVjp(mul(x, x)), POINT, linspace(1, -1, 6)).tangent,
      xs.map((v, i) => sigma(v * v) * 2 * v * (t[i] as number)),
      1e-12,
    )
  })

  it('a primitive with two results: the gradient with both used, and with one', () => {
    // s = sin x, c = cos x: d/dx (s^2 + c sin s) = 2 s cos x - sin x sin s + c cos(s) cos x
    const both = grad((x: Value) => {
      const [s, c] = bind(sincosPrimitive, [x], null) as [Value, Value]
      return sum(add(mul(s, s), mul(c, sin(s))))
    })(POINT)
    expectClose(
      both,
      xs.map((v) => {
        const s = Math.sin(v)
        return 2 * s * Math.cos(v) - Math.sin(v) * Math.sin(s) + Math.cos(v) * Math.cos(s) * Math.cos(v)
      }),
      1e-12,
    )
    // d/dx (cos x x) = cos x - x sin x
    const one = grad((x: Value) => sum(mul(bind(sincosPrimitive, [x], null)[1] as Value, x)))(POINT)
    expectClose(
      one,
      xs.map((v) => Math.cos(v) - v * Math.sin(v)),
      1e-12,
    )
  })

  it('signed zeros and NaN cotangents: the pullback is g (3 + 2 x), a NaN stays NaN and nothing else turns NaN', () => {
    const x = [2, -2, 0, -0, 1.5, -1]
    const g = [-0, -0, -0, 0, Number.NaN, -0]
    const { pullback } = vjp((v: Value) => add(mul(v, 3), mul(v, v)), tensor(x))
    const got = flat(pullback(tensor(g)))
    expect(got.map(Number.isNaN)).toEqual(g.map(Number.isNaN))
    for (const [i, v] of got.entries())
      if (!Number.isNaN(v)) expect(v).toBeCloseTo((g[i] as number) * (3 + 2 * (x[i] as number)), 14)
  })

  it('one output returned twice, with cotangents that cancel to the last bits', () => {
    const point = [0.5, -0.25]
    const { pullback } = vjp((v: Value) => {
      const y = mul(v, v)
      return [y, y, sin(v)]
    }, tensor(point))
    const got = flat(pullback([tensor([1e16, -0]), tensor([1, -0]), tensor([-1e16, 0])]))
    const want = point.map((v, i) => ([1e16, 0][i] as number) * 2 * v + 1 * 2 * v + (i === 0 ? -1e16 : 0) * Math.cos(v))
    for (const [i, v] of got.entries()) expect(Math.abs(v - (want[i] as number))).toBeLessThanOrEqual(4)
  })

  it('backward to an intermediate, an unused leaf and a repeated leaf', () => {
    const trace = reverseTrace(1)
    const x = trace.leafOf(tensor([0.5, 2]))
    const unused = trace.leafOf(tensor(3))
    const mid = sin(x) as ReverseValue
    const y = sum(mul(mid, mul(x, x))) as ReverseValue
    const [gx, gmid, gunused, gx2] = backward([y], [tensor(1)], [x, mid, unused, x])
    const v = [0.5, 2]
    expectClose(
      gx as Value,
      v.map((a) => Math.cos(a) * a * a + 2 * a * Math.sin(a)),
      1e-14,
    )
    expectClose(
      gmid as Value,
      v.map((a) => a * a),
      1e-14,
    )
    expect(toFlat(gunused as Value)).toEqual([0])
    expect(toFlat(gx2 as Value)).toEqual(toFlat(gx as Value))
  })
})

describe('backward and pullbackOf', () => {
  it('pullbackOf sorts once and gives the bits backward gives, call after call', () => {
    const trace = reverseTrace(1)
    const a = trace.leafOf(tensor(0.7))
    const b = trace.leafOf(tensor(-1.3))
    const y = scalarChain({ a, b }) as ReverseValue
    const pullback = pullbackOf([y], [a, b])
    const seeds = [tensor(1), tensor(-0.5), tensor(-0), tensor(1)]
    for (const seed of seeds) {
      const once = backward([y], [seed], [a, b]).flatMap((g) => toFlat(g))
      expect(exact(pullback([seed]).flatMap((g) => toFlat(g)))).toEqual(exact(once))
    }
  })

  it('gives zeros for a leaf of another trace and refuses outputs of two traces', () => {
    const one = reverseTrace(1)
    const other = reverseTrace(1)
    const x = one.leafOf(tensor([1, 2]))
    const z = other.leafOf(tensor([3, 4]))
    const y = sum(mul(x, x)) as ReverseValue
    const w = sum(mul(z, z)) as ReverseValue
    const [gx, gz] = backward([y], [tensor(1)], [x, z])
    expect(toArray(gx as Value)).toEqual([2, 4])
    expect(toArray(gz as Value)).toEqual([0, 0])
    expect(() => backward([y, w], [tensor(1), tensor(1)], [x, z])).toThrow(/one reverse trace/)
  })
})
