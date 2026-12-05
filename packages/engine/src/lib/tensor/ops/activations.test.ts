import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, taylorCoefficients, vmap } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import type { ActivationKernel } from '../backend.ts'
import {
  abs,
  add,
  cast,
  clip,
  div,
  expm1,
  fusedActivation,
  greater,
  minimum,
  mul,
  neg,
  pow,
  reshape,
  sigmoid,
  sliceAxis,
  softplus,
  sum,
  tanh,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../index.ts'

// The fused activations against the chains of operations they replace (the functions of `nn` as they were written before):
// the value is the chain's to the bit, over random points and the special values (NaN, the infinities, zeros of both signs,
// the huge and the tiny), and in float32 (which takes the chain); the gradient is the closed form, within the last bits of the
// chain's (1e-14 of the largest entry here; measured about 3e-16); the derivative rules are checked at the second order and under
// vmap, and a gradient taken under another transformation (from operations) equals the fused one to the bit.

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI)

interface Case {
  readonly scalars: readonly number[]
  readonly chain: (v: Value) => Value
}

const CASES: Record<ActivationKernel, Case> = {
  silu: { scalars: [], chain: (v) => mul(v, sigmoid(v)) },
  mish: { scalars: [], chain: (v) => mul(v, tanh(softplus(v))) },
  elu: { scalars: [0.7], chain: (v) => where(greater(v, 0), v, mul(expm1(minimum(v, 0)), 0.7)) },
  selu: {
    scalars: [1.6732632423543772, 1.0507009873554805],
    chain: (v) => mul(where(greater(v, 0), v, mul(expm1(minimum(v, 0)), 1.6732632423543772)), 1.0507009873554805),
  },
  celu: { scalars: [1.5], chain: (v) => where(greater(v, 0), v, mul(expm1(div(minimum(v, 0), 1.5)), 1.5)) },
  leakyRelu: { scalars: [0.2], chain: (v) => where(greater(v, 0), v, mul(v, 0.2)) },
  hardswish: { scalars: [], chain: (v) => mul(v, div(clip(add(v, 3), 0, 6), 6)) },
  softsign: { scalars: [], chain: (v) => div(v, add(abs(v), 1)) },
  logsigmoid: { scalars: [], chain: (v) => neg(softplus(neg(v))) },
  softplusBeta: {
    scalars: [1.5, 20],
    chain: (v) => {
      const bx = mul(v, 1.5)
      return where(greater(bx, 20), v, div(softplus(bx), 1.5))
    },
  },
  geluTanh: {
    scalars: [],
    chain: (v) => mul(mul(v, 0.5), add(tanh(mul(add(v, mul(pow(v, 3), 0.044715)), SQRT_2_OVER_PI)), 1)),
  },
}

const KINDS = Object.keys(CASES) as ActivationKernel[]
const bits = (v: Value): number[] => Array.from(toFlat(v))
const n = (seed: number, shape: number[], scale = 1): Value => mul(normal(key(seed), shape), scale)
const SPECIAL = [
  0,
  -0,
  1,
  -1,
  3,
  -3,
  3.0000001,
  -2.9999999,
  20,
  -20,
  21 / 1.5,
  40,
  -40,
  700,
  -800,
  1e-300,
  -1e-300,
  1e300,
  -1e300,
]
const special = tensor([...SPECIAL, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])

const apply = (kind: ActivationKernel, x: Value): Value => fusedActivation(kind, x, (CASES[kind] as Case).scalars)

describe('the fused activations: the value is the chain of operations, bit for bit', () => {
  for (const kind of KINDS) {
    it(kind, () => {
      const { chain } = CASES[kind]
      for (const x of [n(1, [64, 8], 5), n(2, [200], 0.01), n(3, [200], 40), special]) {
        expect(bits(apply(kind, x))).toEqual(bits(chain(x)))
      }
    })

    it(`${kind} in float32 takes the chain`, () => {
      const x = cast(n(4, [100], 4), 'float32')
      const y = apply(kind, x)
      expect(y.dtype).toBe('float32')
      expect(bits(y)).toEqual(bits(CASES[kind].chain(x)))
    })
  }

  it('keeps the shape, and works on a scalar and on an empty tensor', () => {
    expect(apply('silu', zeros([2, 0, 3]) as Value).shape).toEqual([2, 0, 3])
    expect(bits(apply('silu', tensor(0)))).toEqual([0])
  })
})

describe('the fused activations: the derivatives', () => {
  for (const kind of KINDS) {
    it(`${kind}: checkPrimitive to the second order and under vmap`, () => {
      const f = (x: Value): Value => apply(kind, x)
      // Random points are away from the kinks; the softplus bends at 20 / 1.5, so a wide spread covers both sides.
      const x = kind === 'softplusBeta' ? n(5, [12], 12) : n(5, [12], 2)
      expect(checkPrimitive(f, [x], { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
    })

    it(`${kind}: the gradient is the chain's within the last bits, and fused equals operations to the bit`, () => {
      const { chain } = CASES[kind]
      const x = n(6, [400], 4)
      const cotangent = n(7, [400])
      const fusedGrad = grad((v: Value) => sum(mul(apply(kind, v), cotangent)))(x) as Value
      const chained = grad((v: Value) => sum(mul(chain(v), cotangent)))(x) as Value
      const a = bits(fusedGrad)
      const b = bits(chained)
      const scale = Math.max(...b.map(Math.abs))
      expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / scale).toBeLessThan(1e-14)
      // Under `jvp` the values are traced, so the slope comes from operations.
      const viaOperations = jvp(
        (v: Value) => grad((u: Value) => sum(mul(apply(kind, u), cotangent)))(v) as Value,
        x,
        zeros([400]) as Value,
      ).out
      expect(bits(viaOperations)).toEqual(a)
    })
  }

  it('the forward-mode tangent is the slope times the tangent, fused and from operations alike', () => {
    for (const kind of KINDS) {
      const x = n(8, [50], 3)
      const t = n(9, [50])
      const direct = jvp((v: Value) => apply(kind, v), x, t).tangent
      const nested = jvp((v: Value) => jvp((u: Value) => apply(kind, u), v, t).tangent, x, zeros([50]) as Value).out
      expect(bits(nested)).toEqual(bits(direct))
    }
  })

  it('the Taylor series through the fused activation equal those of the chain', () => {
    for (const kind of KINDS) {
      const x = n(11, [6], 2)
      const direction = n(12, [6])
      const fused = taylorCoefficients((u: Value) => apply(kind, u), x, direction, 3)
      const chained = taylorCoefficients(CASES[kind].chain, x, direction, 3)
      fused.forEach((term, k) => {
        const a = bits(term)
        const b = bits(chained[k] as Value)
        const scale = Math.max(1, ...b.map(Math.abs))
        expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / scale).toBeLessThan(1e-10)
      })
    }
  })

  it('the slope at a kink is the slope of the side PyTorch takes, and a NaN stays NaN', () => {
    const slope = (kind: ActivationKernel, at: number): number =>
      toFlat(grad((v: Value) => sum(apply(kind, v)))(tensor([at]) as Value) as Value)[0] as number
    expect(slope('leakyRelu', 0)).toBe(0.2)
    expect(slope('elu', 0)).toBe(0.7)
    expect(slope('celu', 0)).toBe(1)
    expect(slope('selu', 0)).toBeCloseTo(1.6732632423543772 * 1.0507009873554805, 15)
    expect(slope('hardswish', -3)).toBe(-0.5)
    expect(slope('hardswish', 3)).toBe(1.5)
    expect(slope('hardswish', -4)).toBe(0)
    expect(slope('hardswish', 4)).toBe(1)
    expect(slope('softsign', 0)).toBe(1)
    expect(slope('softplusBeta', 14)).toBe(1)
    // The leaky ReLU picks its side by a comparison, which is false for a NaN: its slope there is the negative side's, as the chain's was.
    for (const kind of KINDS) if (kind !== 'leakyRelu') expect(slope(kind, Number.NaN)).toBeNaN()
    expect(slope('leakyRelu', Number.NaN)).toBe(0.2)
  })

  it('is stable at large arguments: the gradient of the sigmoid family saturates without NaN', () => {
    const x = tensor([-800, -40, 40, 800])
    for (const kind of ['silu', 'mish', 'logsigmoid', 'softsign', 'geluTanh'] as ActivationKernel[]) {
      const g = bits(grad((v: Value) => sum(apply(kind, v)))(x) as Value)
      expect(g.every(Number.isFinite)).toBe(true)
    }
    const silu = bits(grad((v: Value) => sum(apply('silu', v)))(x) as Value)
    expect(silu.map((v) => Math.round(v * 1e12) / 1e12 + 0)).toEqual([0, 0, 1, 1])
    // The slope of Mish comes from one exponential whose argument stops at 30: it is 1 beyond, and 0 far below, with no overflow.
    const mish = bits(
      grad((v: Value) => sum(apply('mish', v)))(tensor([-800, -40, 30, 31, 100, 800]) as Value) as Value,
    )
    expect(mish.map((v) => Math.round(v * 1e12) / 1e12 + 0)).toEqual([0, 0, 1, 1, 1, 1])
  })

  it('per-example gradients: vmap over grad equals the loop of gradients, to the bit', () => {
    for (const kind of KINDS) {
      const xs = n(13, [4, 6], 2)
      const gradient = (x: Value): Value => grad((v: Value) => sum(apply(kind, v)))(x) as Value
      const batched = vmap(gradient, [0])(xs)
      const looped = Array.from({ length: 4 }, (_, i) =>
        bits(gradient(reshape(sliceAxis(xs, 0, i, i + 1), [6]))),
      ).flat()
      expect(bits(batched)).toEqual(looped)
    }
  })

  it('batches under vmap like a loop', () => {
    for (const kind of KINDS) {
      const xs = n(10, [4, 6], 2)
      const batched = vmap((x: Value) => apply(kind, x), [0])(xs)
      expect(bits(batched)).toEqual(bits(apply(kind, xs)))
    }
  })
})
