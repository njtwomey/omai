import { describe, expect, it } from 'vitest'
import { checkPrimitive, computationGraph, grad, graphStats, hessian, jvp } from '../../autodiff/index.ts'
import {
  add,
  clip,
  concat,
  exp,
  fromStorage,
  greater,
  lessEqual,
  log1p,
  maximum,
  minimum,
  mul,
  neg,
  pow,
  relu,
  sigmoid,
  softplus,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../index.ts'

// The fused composites (tensor review TB-4, TB-11, TB-20): softplus and relu are primitives with one kernel each, the slopes of
// sigmoid and of maximum, minimum and clip are one kernel each, and pow with a plain exponent 2 is a product. Their values are
// the compositions' to the bit; the derivative of softplus is the standard sigmoid(x), which moves the gradient by at most two
// units in the last place (decided), and the others keep their gradients to the bit.

const flat = (v: Value): number[] => Array.from(toFlat(v))

/** Ordinary values over many scales with the special ones: signed zeros, subnormals, NaN, infinities, overflow edges. */
function inputs(): number[] {
  const special = [
    0,
    -0,
    Number.NaN,
    Infinity,
    -Infinity,
    5e-324,
    -5e-324,
    1e-300,
    1e-20,
    1e-8,
    0.3,
    -0.3,
    1,
    -1,
    8,
    -8,
  ]
  const large = [9.5, -9.5, 19, 20, -25, 36, 40, 300, -300, 709, 710, -745, -746, 800, -800, 1e300, -1e300]
  const out = [...special, ...large]
  let state = 7
  for (let i = 0; i < 400; i++) {
    state = (state * 1103515245 + 12345) % 2147483648
    out.push((state / 2147483648 - 0.5) * 10 ** ((i % 6) - 2))
  }
  return out
}

function column(dtype: 'float64' | 'float32'): Tensor {
  const xs = inputs()
  return fromStorage(dtype === 'float64' ? Float64Array.from(xs) : Float32Array.from(xs), [xs.length], dtype)
}

function bitsEqual(got: Value, want: Value): void {
  const g = flat(got)
  const w = flat(want)
  expect(g.length).toBe(w.length)
  for (let i = 0; i < w.length; i++) if (!Object.is(g[i], w[i])) expect.fail(`element ${i}: ${g[i]}, expected ${w[i]}`)
}

/** The distance between two doubles in units in the last place. */
function ulps(a: number, b: number): number {
  if (Object.is(a, b)) return 0
  const view = new DataView(new ArrayBuffer(16))
  view.setFloat64(0, a)
  view.setFloat64(8, b)
  const key = (offset: number): bigint => {
    const bits = view.getBigInt64(offset)
    return bits < 0n ? -(bits & 0x7fffffffffffffffn) : bits
  }
  const d = key(0) - key(8)
  return Number(d < 0n ? -d : d)
}

// The compositions the primitives replaced, kept as the references.
function softplusComposed(v: Value): Value {
  const positive = greater(v, 0)
  const pos = where(positive, v, 0)
  const negative = where(positive, 0, v)
  return where(positive, add(pos, log1p(exp(neg(pos)))), log1p(exp(negative)))
}

const reluComposed = (v: Value): Value => where(lessEqual(v, 0), 0, v)

/** sigmoid(x), computed without cancellation, in double. */
const logistic = (x: number): number => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)))

describe('softplus as one primitive', () => {
  it.each(['float64', 'float32'] as const)('%s: the values of the composition, bit for bit', (dtype) => {
    const x = column(dtype)
    bitsEqual(softplus(x), softplusComposed(x))
  })

  it('has the derivative sigmoid(x): the closed form, and within two units in the last place of the composition', () => {
    const x = column('float64')
    const g = flat(grad((v: Value) => sum(softplus(v)))(x))
    bitsEqual(tensor(g), sigmoid(x))
    const composed = flat(grad((v: Value) => sum(softplusComposed(v)))(x))
    const xs = inputs()
    xs.forEach((u, i) => {
      if (Number.isNaN(u)) expect(g[i]).toBeNaN()
      else {
        expect(Math.abs((g[i] as number) - logistic(u))).toBeLessThanOrEqual(1.2e-16 * logistic(u))
        expect(ulps(g[i] as number, composed[i] as number)).toBeLessThanOrEqual(2)
      }
    })
    expect(g.slice(0, 2)).toEqual([0.5, 0.5])
    expect(flat(jvp(softplus, tensor([0, 30, -30]), tensor([2, 1, 1])).tangent)).toEqual([
      1,
      logistic(30),
      logistic(-30),
    ])
  })

  it('has the second derivative sigmoid(x) sigmoid(-x)', () => {
    const xs = [-30, -2, -1e-8, 0, 1e-8, 0.3, 2, 30]
    const h = flat(hessian((v: Value) => sum(softplus(v)))(tensor(xs)))
    xs.forEach((x, i) => {
      const want = logistic(x) * logistic(-x)
      expect(Math.abs((h[i * xs.length + i] as number) - want)).toBeLessThanOrEqual(2.3e-16 * want)
    })
  })

  it('passes the conformance check to second order', () => {
    expect(checkPrimitive(softplus, [tensor([-3, -0.4, 0.2, 1.5, 6])], { order: 2 }).failures).toEqual([])
  })
})

describe('relu as one primitive', () => {
  it.each(['float64', 'float32'] as const)('%s: max(x, 0) with NaN kept, the values of the selection', (dtype) => {
    const x = column(dtype)
    bitsEqual(relu(x), reluComposed(x))
    expect(Object.is(flat(relu(tensor([-0]))).at(0), 0)).toBe(true)
  })

  it('keeps int32, and takes bool as int32 (numpy maximum(x, 0))', () => {
    const ints = relu(tensor([-2, 0, 3], { dtype: 'int32' }))
    expect(ints.dtype).toBe('int32')
    expect(flat(ints)).toEqual([0, 0, 3])
    const bools = relu(tensor([true, false]))
    expect(bools.dtype).toBe('int32')
    expect(flat(bools)).toEqual([1, 0])
  })

  it('has the gradient of the selection: 1 above 0, 0 at and below, the cotangent through NaN', () => {
    const x = column('float64')
    bitsEqual(grad((v: Value) => sum(mul(relu(v), 3)))(x), grad((v: Value) => sum(mul(reluComposed(v), 3)))(x))
    expect(flat(grad((v: Value) => sum(relu(v)))(tensor([-1, -0, 0, 2, Number.NaN])))).toEqual([0, 0, 0, 1, 1])
    expect(flat(jvp(relu, tensor([-1, 0, 2]), tensor([5, 5, 5])).tangent)).toEqual([0, 0, 5])
    expect(checkPrimitive(relu, [tensor([-3, -0.4, 0.2, 1.5])], { order: 2 }).failures).toEqual([])
  })
})

// Tensor review TB-8: a selection gives no cotangent to a branch that nothing tracked depends on (the constant 0 of a mask),
// and concat gives no slice to a constant piece. The graph of a function that takes a gradient records every operation of the
// backward pass that depends on the input; the cotangent flowing into the selection is the input itself, so a cotangent for
// the constant branch would show as a third selection.
describe('no cotangents for constants', () => {
  const x = tensor([-1, 2, 0.5, -3])
  const counts = (f: (v: Value) => Value): Record<string, number> =>
    graphStats(computationGraph(f, x)).operationCounts as Record<string, number>

  it('where: one selection forward and one backward, for the tracked branch only', () => {
    const f = (v: Value): Value => grad((u: Value) => sum(mul(where(greater(u, 0), u, 0), u)))(v)
    expect(counts(f)['where']).toBe(2)
    const r = (v: Value): Value => grad((u: Value) => sum(mul(relu(u), u)))(v)
    expect(counts(r)['where']).toBe(1)
    expect(counts(r)['relu']).toBe(1)
  })

  it('concat: a slice of the cotangent for the tracked piece only', () => {
    const f = (v: Value): Value =>
      grad((u: Value) => sum(mul(concat([u, tensor([1, 2])]), concat([tensor([3, 4]), u]))))(v)
    expect(counts(f)['slice']).toBe(2)
  })
})

describe('the slope of sigmoid as one kernel', () => {
  it('keeps the gradient of sigmoid(x) sigmoid(-x) to the bit', () => {
    const x = column('float64')
    bitsEqual(grad((v: Value) => sum(sigmoid(v)))(x), mul(sigmoid(x), sigmoid(neg(x))))
  })

  it('has the second derivative -sigmoid(x) sigmoid(-x) tanh(x / 2), without cancellation near 0', () => {
    const xs = [-30, -2, -1e-8, 1e-20, 1e-8, 1e-4, 0.3, 2, 8.5, 30]
    const h = flat(hessian((v: Value) => sum(sigmoid(v)))(tensor(xs)))
    xs.forEach((x, i) => {
      const want = -logistic(x) * logistic(-x) * Math.tanh(x / 2)
      expect(Math.abs((h[i * xs.length + i] as number) - want)).toBeLessThanOrEqual(4.5e-16 * Math.abs(want))
    })
    expect(checkPrimitive(sigmoid, [tensor([-3, -0.4, 0.2, 1.5])], { order: 2 }).failures).toEqual([])
  })
})

describe('maximum, minimum and clip with a one-kernel share', () => {
  it('share the gradient equally at ties and give the other operand everything for NaN, as before', () => {
    const a = tensor([1, 2, 0, Number.NaN, 3])
    const b = tensor([1, 1, 2, 1, Number.NaN])
    const ga = (f: (x: Value, y: Value) => Value): number[] => flat(grad((x: Value) => sum(f(x, b)))(a))
    const gb = (f: (x: Value, y: Value) => Value): number[] => flat(grad((y: Value) => sum(f(a, y)))(b))
    expect(ga(maximum)).toEqual([0.5, 1, 0, 0, 0])
    expect(gb(maximum)).toEqual([0.5, 0, 1, 1, 1])
    expect(ga(minimum)).toEqual([0.5, 0, 1, 0, 0])
    expect(gb(minimum)).toEqual([0.5, 1, 0, 1, 1])
    expect(flat(jvp((x: Value) => maximum(x, b), a, tensor([4, 4, 4, 4, 4])).tangent)).toEqual([2, 4, 0, 0, 0])
  })

  it('clip passes the whole cotangent inside, half at a bound, none outside', () => {
    const g = flat(grad((v: Value) => sum(clip(v, 0, 1)))(tensor([-1, 0, 0.5, 1, 2])))
    expect(g).toEqual([0, 0.5, 1, 0.5, 0])
    expect(flat(grad((v: Value) => sum(clip(v, 1, 1)))(tensor([1])))).toEqual([0.25])
    const lohi = grad((p: { lo: Value; hi: Value }) => sum(clip(tensor([-1, 0.5, 2]), p.lo, p.hi)))({
      lo: tensor(0),
      hi: tensor(1),
    })
    expect(flat(lohi.lo)).toEqual([1])
    expect(flat(lohi.hi)).toEqual([1])
  })

  it('passes the conformance check', () => {
    expect(checkPrimitive(maximum, [tensor([0.3, -2, 5]), tensor([1, -3, 2])]).failures).toEqual([])
    expect(checkPrimitive(minimum, [tensor([0.3, -2, 5]), tensor([1, -3, 2])]).failures).toEqual([])
  })
})

describe('pow with the plain exponent 2', () => {
  it.each(['float64', 'float32'] as const)('%s: x ** 2 to the bit, with the gradient 2x of the power rule', (dtype) => {
    const x = column(dtype)
    const two = fromStorage(dtype === 'float64' ? Float64Array.of(2) : Float32Array.of(2), [], dtype)
    bitsEqual(pow(x, 2), pow(x, two))
    bitsEqual(grad((v: Value) => sum(pow(v, 2)))(x), grad((v: Value) => sum(pow(v, two)))(x))
  })

  it('keeps the dtype rules of pow: integers and bools give float64', () => {
    expect(pow(tensor([3], { dtype: 'int32' }), 2).dtype).toBe('float64')
    expect(flat(pow(tensor([true, false]), 2))).toEqual([1, 0])
    expect(flat(hessian((v: Value) => sum(pow(v, 2)))(tensor([1.5, -3])))).toEqual([2, 0, 0, 2])
  })
})
