import { describe, expect, it } from 'vitest'
import { jvp } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  arange,
  cast,
  div,
  type FusedUpdate,
  fusedUpdate,
  maximum,
  mul,
  reshape,
  roll,
  sign,
  sin,
  sqrt,
  square,
  sub,
  type Tensor,
  tensor,
  toFlat,
  type Value,
} from '../index.ts'

// The fused optimiser updates equal the chains of operations they replace, bit for bit, for ordinary values and for zeros of
// both signs, tiny and huge numbers, NaN and the infinities. The references are the compositions (the formulas of
// optim/transform.ts, adaptive.ts and first-order.ts as they were written before the kernels), one operation at a time.

type Reference = (x: readonly Value[], s: readonly number[]) => Value[]

const n = (x: number | undefined): number => x as number

const adamMoments = (g: Value, m: Value, v: Value, s: readonly number[]): { mu: Value; nu: Value } => ({
  mu: add(mul(m, n(s[0])), mul(g, n(s[1]))),
  nu: add(mul(v, n(s[2])), mul(square(g), n(s[3]))),
})

const lerpMoments = (g: Value, m: Value, v: Value, s: readonly number[]): { mu: Value; nu: Value } => ({
  mu: add(m, mul(sub(g, m), n(s[0]))),
  nu: add(mul(v, n(s[1])), mul(square(g), n(s[2]))),
})

const references: Record<FusedUpdate, Reference> = {
  adam: ([g, m, v], s) => {
    const { mu, nu } = adamMoments(g as Value, m as Value, v as Value, s)
    return [mu, nu, div(div(mu, n(s[4])), add(div(sqrt(nu), n(s[5])), n(s[6])))]
  },
  adamMax: ([g, m, v, vm], s) => {
    const { mu, nu } = adamMoments(g as Value, m as Value, v as Value, s)
    const top = maximum(nu, vm as Value)
    return [mu, nu, top, div(div(mu, n(s[4])), add(div(sqrt(top), n(s[5])), n(s[6])))]
  },
  adamax: ([g, m, u], s) => {
    const mu = add(mul(m as Value, n(s[0])), mul(g as Value, n(s[1])))
    const nu = maximum(mul(u as Value, n(s[2])), add(abs(g as Value), n(s[3])))
    return [mu, nu, div(mu, mul(nu, n(s[4])))]
  },
  nadam: ([g, m, v], s) => {
    const { mu, nu } = lerpMoments(g as Value, m as Value, v as Value, s)
    const denom = add(sqrt(div(nu, n(s[3]))), n(s[4]))
    return [mu, nu, add(mul(div(g as Value, denom), n(s[5])), mul(div(mu, denom), n(s[6])))]
  },
  radam: ([g, m, v], s) => {
    const { mu, nu } = lerpMoments(g as Value, m as Value, v as Value, s)
    const hat = div(mu, n(s[3]))
    return [mu, nu, mul(mul(hat, div(n(s[4]), add(sqrt(nu), n(s[5])))), n(s[6]))]
  },
  radamWarm: ([g, m, v], s) => {
    const { mu, nu } = lerpMoments(g as Value, m as Value, v as Value, s)
    return [mu, nu, div(mu, n(s[3]))]
  },
  rms: ([g, v], s) => {
    const nu = add(mul(v as Value, n(s[0])), mul(square(g as Value), n(s[1])))
    return [nu, div(g as Value, add(sqrt(nu), n(s[2])))]
  },
  rmsCentred: ([g, v, m], s) => {
    const nu = add(mul(v as Value, n(s[0])), mul(square(g as Value), n(s[1])))
    const mu = add(m as Value, mul(sub(g as Value, m as Value), n(s[1])))
    return [nu, mu, div(g as Value, add(sqrt(sub(nu, square(mu))), n(s[2])))]
  },
  adagrad: ([g, acc], s) => {
    const total = add(acc as Value, square(g as Value))
    return [total, div(g as Value, add(sqrt(total), n(s[0])))]
  },
  adadelta: ([g, v, u], s) => {
    const squareAvg = add(mul(v as Value, n(s[0])), mul(square(g as Value), n(s[1])))
    const delta = mul(div(sqrt(add(u as Value, n(s[2]))), sqrt(add(squareAvg, n(s[2])))), g as Value)
    return [squareAvg, delta, add(mul(u as Value, n(s[0])), mul(square(delta), n(s[1])))]
  },
  lion: ([g, m], s) => [
    sign(add(mul(g as Value, n(s[1])), mul(m as Value, n(s[0])))),
    add(mul(m as Value, n(s[2])), mul(g as Value, n(s[3]))),
  ],
  momentum: ([g, t], s) => [add(mul(g as Value, n(s[0])), mul(t as Value, n(s[1])))],
  nesterov: ([g, t], s) => {
    const trace = add(mul(g as Value, n(s[0])), mul(t as Value, n(s[1])))
    return [trace, add(g as Value, mul(trace, n(s[1])))]
  },
  advi: ([g, v], s) => {
    const nu = add(mul(square(g as Value), n(s[0])), mul(v as Value, n(s[1])))
    return [nu, div(g as Value, add(sqrt(nu), n(s[2])))]
  },
  decay: ([g, p], s) => [add(g as Value, mul(p as Value, n(s[0])))],
}

// The operands and plain numbers of each kind, as the optimisers form them (`1 - b` computed, not typed).
const kinds: readonly { kind: FusedUpdate; inputs: number; scalars: readonly number[] }[] = [
  { kind: 'adam', inputs: 3, scalars: [0.9, 1 - 0.9, 0.999, 1 - 0.999, 1 - 0.9 ** 3, Math.sqrt(1 - 0.999 ** 3), 1e-8] },
  { kind: 'adamMax', inputs: 4, scalars: [0.8, 1 - 0.8, 0.99, 1 - 0.99, 1 - 0.8 ** 5, Math.sqrt(1 - 0.99 ** 5), 1e-6] },
  { kind: 'adamax', inputs: 3, scalars: [0.9, 1 - 0.9, 0.999, 1e-8, 1 - 0.9 ** 4] },
  { kind: 'nadam', inputs: 3, scalars: [1 - 0.9, 0.999, 1 - 0.999, 1 - 0.999 ** 2, 1e-8, 0.43, 0.61] },
  {
    kind: 'radam',
    inputs: 3,
    scalars: [1 - 0.9, 0.999, 1 - 0.999, 1 - 0.9 ** 8, Math.sqrt(1 - 0.999 ** 8), 1e-8, 0.27],
  },
  { kind: 'radamWarm', inputs: 3, scalars: [1 - 0.9, 0.999, 1 - 0.999, 1 - 0.9 ** 2] },
  { kind: 'rms', inputs: 2, scalars: [0.99, 1 - 0.99, 1e-8] },
  { kind: 'rmsCentred', inputs: 3, scalars: [0.9, 1 - 0.9, 1e-6] },
  { kind: 'adagrad', inputs: 2, scalars: [1e-10] },
  { kind: 'adadelta', inputs: 3, scalars: [0.9, 1 - 0.9, 1e-6] },
  { kind: 'lion', inputs: 2, scalars: [0.9, 1 - 0.9, 0.99, 1 - 0.99] },
  { kind: 'momentum', inputs: 2, scalars: [1 - 0.1, 0.9] },
  { kind: 'nesterov', inputs: 2, scalars: [1, 0.8] },
  { kind: 'advi', inputs: 2, scalars: [0.1, 1 - 0.1, 1] },
  { kind: 'decay', inputs: 2, scalars: [0.01] },
]

// Values that smooth data never reaches, rolled so that the operands of a kind differ.
const special = tensor([
  0,
  -0,
  1e-300,
  -1e-300,
  1e300,
  -1e300,
  1,
  -1,
  3e-9,
  0.5,
  7,
  Number.NaN,
  Number.POSITIVE_INFINITY,
  Number.NEGATIVE_INFINITY,
  2.5,
  -0.25,
])

function operands(count: number, shape: 'smooth' | 'matrix' | 'special'): Tensor[] {
  const out: Tensor[] = []
  for (let k = 0; k < count; k++) {
    if (shape === 'special') out.push(roll(special, 3 * k + 1) as Tensor)
    else {
      const wave = sin(add(mul(arange(35), 0.37 * (k + 1)), k)) as Tensor
      out.push((shape === 'matrix' ? reshape(wave, [5, 7]) : wave) as Tensor)
    }
  }
  return out
}

const sameBits = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((x, i) => Object.is(x, b[i]))

describe('fusedUpdate equals the composition of operations bit for bit', () => {
  for (const { kind, inputs, scalars } of kinds) {
    for (const shape of ['smooth', 'matrix', 'special'] as const) {
      it(`${kind} on ${shape} operands`, () => {
        const xs = operands(inputs, shape)
        const fused = fusedUpdate(kind, xs, scalars)
        const composed = references[kind](xs, scalars)
        expect(fused).toBeDefined()
        expect(fused?.length).toBe(composed.length)
        for (const [j, out] of (fused ?? []).entries()) {
          const expected = composed[j] as Value
          expect(out.shape).toEqual(expected.shape)
          expect(out.dtype).toBe('float64')
          expect(sameBits(toFlat(out), toFlat(expected))).toBe(true)
        }
      })
    }
  }

  it('momentum with a gradient weight of one is the sum with the gradient itself', () => {
    const [g, t] = operands(2, 'special') as [Tensor, Tensor]
    const out = fusedUpdate('momentum', [g, t], [1, 0.9])
    expect(sameBits(toFlat(out?.[0] as Tensor), toFlat(add(g, mul(t, 0.9))))).toBe(true)
  })
})

describe('fusedUpdate declines what it does not take', () => {
  it('writes to no operand and returns fresh storage', () => {
    const xs = operands(3, 'smooth')
    const before = xs.map((x) => toFlat(x))
    const out = fusedUpdate('adam', xs, [0.9, 0.1, 0.999, 0.001, 0.1, 0.03, 1e-8]) ?? []
    xs.forEach((x, i) => {
      expect(sameBits(toFlat(x), before[i] as number[])).toBe(true)
    })
    for (const o of out) for (const x of xs) expect(o.data).not.toBe(x.data)
  })

  it('returns undefined for float32 operands and for shapes that differ', () => {
    const [g, p] = operands(2, 'smooth') as [Tensor, Tensor]
    expect(fusedUpdate('decay', [cast(g, 'float32'), cast(p, 'float32')], [0.5])).toBeUndefined()
    expect(fusedUpdate('decay', [g, reshape(p, [5, 7])], [0.5])).toBeUndefined()
    expect(fusedUpdate('decay', [g, tensor([1])], [0.5])).toBeUndefined()
  })

  it('returns undefined for a traced operand, so that the composition stays differentiable', () => {
    const [g, p] = operands(2, 'smooth') as [Tensor, Tensor]
    let inside: readonly Tensor[] | undefined = []
    const r = jvp(
      (x: Value) => {
        inside = fusedUpdate('decay', [x, p], [0.5])
        return add(x, mul(p, 0.5))
      },
      g,
      g,
    )
    expect(inside).toBeUndefined()
    expect(sameBits(toFlat(r.out as Value), toFlat(fusedUpdate('decay', [g, p], [0.5])?.[0] as Tensor))).toBe(true)
  })

  it('refuses a wrong number of operands or plain numbers', () => {
    const [g] = operands(1, 'smooth') as [Tensor]
    expect(() => fusedUpdate('adam', [g], [0.9])).toThrow(OmaiError)
    expect(() => fusedUpdate('decay', [g, g], [])).toThrow(OmaiError)
  })
})
