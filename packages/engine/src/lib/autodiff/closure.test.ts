import { describe, expect, it } from 'vitest'
import { isOmaiError } from '../base/index.ts'
import {
  add,
  cos,
  isTraced,
  matmul,
  mul,
  primalOf,
  sin,
  sum,
  type Tensor,
  tanh,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { checkpoint, customJvp, customVjp } from './custom.ts'
import { grad, hessian, hvp, jvp } from './transforms.ts'
import { vmap } from './vmap.ts'

const w = tensor([3, 4])
const c = tensor([5, 6])

function close(got: Value, want: readonly number[], tol = 1e-12): void {
  expect(isTraced(got)).toBe(false)
  const g = toFlat(got)
  expect(g.length).toBe(want.length)
  want.forEach((v, i) => {
    expect(Math.abs((g[i] ?? Number.NaN) - v)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(v)))
  })
}

// An error that says a differentiated value was captured by closure, and by which function.
function rejected(run: () => unknown, name: string): void {
  let caught: unknown
  try {
    run()
  } catch (e) {
    caught = e
  }
  expect(isOmaiError(caught, 'not-differentiable')).toBe(true)
  expect((caught as Error).message).toContain(name)
  expect((caught as Error).message).toMatch(/closes over|captured/)
}

describe('customVjp whose function closes over a differentiated value', () => {
  const make = (v: Value, name: string) => customVjp({ name, forward: (x) => mul(x, v), vjp: (g) => [mul(g, v)] })

  it('is rejected when the captured value is also the argument', () => {
    rejected(() => grad((v: Value) => sum(make(v, 'cvA')(v)))(w), 'cvA')
  })

  it('is rejected when the argument is a constant (the custom rule would be silently bypassed)', () => {
    rejected(() => grad((v: Value) => sum(make(v, 'cvB')(c)))(w), 'cvB')
  })

  it('is rejected under forward mode and under batching', () => {
    rejected(() => jvp((v: Value) => make(v, 'cvF')(c), w, c), 'cvF')
    rejected(
      () =>
        vmap((v: Value) => make(v, 'cvV')(c))(
          tensor([
            [1, 2],
            [3, 4],
          ]),
        ),
      'cvV',
    )
  })

  it('is rejected at second order and inside nested transforms', () => {
    rejected(() => hessian((v: Value) => sum(make(v, 'cvH')(v)))(w), 'cvH')
    rejected(() => grad((v: Value) => sum(grad((u: Value) => sum(make(v, 'cvN')(u)))(w)))(w), 'cvN')
  })

  it('still accepts a captured constant, and a captured traced value that only decides a number (primalOf)', () => {
    const scale = tensor([2, 3])
    const cv = customVjp({ name: 'cvConst', forward: (x) => mul(x, scale), vjp: (g) => [mul(g, scale)] })
    close(grad((v: Value) => sum(cv(v)))(w), [2, 3])
    // The captured traced value is read through primalOf: the output does not depend on it, as the user wrote.
    const viaPrimal = (v: Value) =>
      customVjp({ name: 'cvPrimal', forward: (x) => mul(x, primalOf(v)), vjp: (g) => [mul(g, primalOf(v))] })
    close(grad((v: Value) => sum(viaPrimal(v)(c)))(w), [0, 0])
  })

  it('works unchanged when the function is passed what it uses', () => {
    const cv = customVjp({
      name: 'cvArgs',
      forward: (x, v) => mul(x, v),
      vjp: (g, [, v]) => [mul(g, v as Value), null],
    })
    close(grad((x: Value) => sum(cv(x, w)))(c), [3, 4])
  })
})

describe('customJvp whose function closes over a differentiated value', () => {
  const make = (v: Value, name: string) =>
    customJvp({
      name,
      forward: (x) => mul(x, v),
      jvp: (_xs, [t]) => (t === null || t === undefined ? null : mul(t, v)),
    })

  it('is rejected, for each way of capturing it', () => {
    rejected(() => grad((v: Value) => sum(make(v, 'cjA')(v)))(w), 'cjA')
    rejected(() => grad((v: Value) => sum(make(v, 'cjB')(c)))(w), 'cjB')
    rejected(() => jvp((v: Value) => make(v, 'cjC')(c), w, c), 'cjC')
  })

  it('accepts a captured constant', () => {
    const cj = make(tensor([2, 3]), 'cjConst')
    close(grad((v: Value) => sum(cj(v)))(w), [2, 3])
    close(jvp(cj, w, c).tangent, [10, 18])
  })
})

describe('checkpoint whose function closes over a differentiated value', () => {
  it('differentiates the captured value that is also the argument: [6, 8], as without the wrapper', () => {
    const f = (v: Value) => sum(checkpoint((x) => mul(x, v))(v))
    close(grad(f)(w), [6, 8])
    close(grad((v: Value) => sum(mul(v, v)))(w), [6, 8])
  })

  it('differentiates the captured value when the argument is a constant', () => {
    close(grad((v: Value) => sum(checkpoint((x) => mul(x, v))(c)))(w), [5, 6])
  })

  it('is right for a two-layer network that captures its parameters, in every policy', () => {
    const x0 = tensor([[0.3, -0.2]])
    const W1 = tensor([
      [0.5, -0.4, 0.2],
      [0.1, 0.3, -0.6],
    ])
    const W2 = tensor([[0.7], [-0.5], [0.4]])
    const net = (layer: (fn: (v: Value) => Value) => (v: Value) => Value) => (p: { W1: Value; W2: Value }) => {
      const h = layer((v) => tanh(matmul(v, p.W1)))(x0)
      return sum(layer((v) => tanh(matmul(v, p.W2)))(h))
    }
    const plain = grad(net((fn) => fn))({ W1, W2 })
    for (const policy of ['nothing', 'matmuls', 'everything', () => true] as const) {
      const got = grad(net((fn) => checkpoint(fn, { policy })))({ W1, W2 })
      close(got.W1, Array.from(toFlat(plain.W1)))
      close(got.W2, Array.from(toFlat(plain.W2)))
    }
  })

  it('is right at second order with a captured parameter', () => {
    const h = (v: Value) => sum(checkpoint((x) => sin(mul(x, v)))(v))
    const hPlain = (v: Value) => sum(sin(mul(v, v)))
    const at = tensor([0.5, 1.5])
    close(hessian(h)(at), Array.from(toFlat(hessian(hPlain)(at))))
  })

  it('nests: a checkpoint inside a checkpoint that closes over a value', () => {
    const f = (v: Value) => sum(checkpoint((x) => checkpoint((y) => mul(y, v))(mul(x, 2)))(v))
    // sum(2 v * v) = 2 sum(v^2): gradient 4 v
    close(grad(f)(w), [12, 16])
  })

  it('keeps its meaning when nothing is captured', () => {
    const cp = checkpoint((x) => tanh(mul(x, x)))
    close(grad((v: Value) => sum(cp(v)))(w), Array.from(toFlat(grad((v: Value) => sum(tanh(mul(v, v))))(w))))
  })
})

describe('checkpoint at second order, in every policy', () => {
  const matmuls = 'matmuls' as const
  const policies = [
    ['nothing', 'nothing'],
    ['everything', 'everything'],
    ['matmuls', matmuls],
    ['predicate', () => true],
    ['predicate (none)', () => false],
  ] as const
  const at = tensor([0.5, 1.5])
  // d2/dx2 sin(x^2) = 2 cos(x^2) - 4 x^2 sin(x^2)
  const closed = Array.from(toFlat(at), (x) => 2 * Math.cos(x * x) - 4 * x * x * Math.sin(x * x))

  for (const [label, policy] of policies) {
    it(`gives the closed-form Hessian with policy ${label}, by forward-over-reverse, reverse-over-reverse and hvp`, () => {
      const cp = checkpoint((v) => sin(mul(v, v)), { policy })
      const f = (v: Value) => sum(cp(v))
      const hess = toFlat(hessian(f)(at))
      expect(Math.abs((hess[0] ?? 0) - (closed[0] ?? 0))).toBeLessThan(1e-12)
      expect(Math.abs((hess[3] ?? 0) - (closed[1] ?? 0))).toBeLessThan(1e-12)
      expect(hess[1]).toBeCloseTo(0, 14)
      expect(hess[2]).toBeCloseTo(0, 14)
      // reverse over reverse: the gradient of <grad f, e_i>
      const rr = grad((v: Value) => sum(mul(grad(f)(v), tensor([1, 0]))))(at)
      expect(Math.abs((toFlat(rr)[0] ?? 0) - (closed[0] ?? 0))).toBeLessThan(1e-12)
      const v = tensor([1, 1])
      close(hvp(f, at, v), closed)
    })
  }

  it('third order (grad of grad of grad) of a scalar function in every policy', () => {
    const x = 0.7
    // d3/dx3 sin(x^2) = -12 x sin(x^2) - 8 x^3 cos(x^2)
    const want = -12 * x * Math.sin(x * x) - 8 * x ** 3 * Math.cos(x * x)
    for (const [, policy] of policies) {
      const cp = checkpoint((v) => sin(mul(v, v)), { policy })
      const d3 = grad((a: Value) => grad((b: Value) => grad((d: Value) => sum(cp(d)))(b))(a))
      expect(Math.abs((toFlat(d3(tensor(x)))[0] ?? 0) - want)).toBeLessThan(1e-12)
    }
  })

  it('a two-matmul network with policy matmuls has the same Hessian as the unwrapped network', () => {
    const W1 = tensor([
      [0.5, -0.4],
      [0.1, 0.3],
    ])
    const W2 = tensor([[0.7], [-0.5]])
    const net = (wrap: (f: (v: Value) => Value) => (v: Value) => Value) => (v: Value) =>
      sum(wrap((x) => matmul(tanh(matmul(x, W1)), W2))(v))
    const x = tensor([[0.3, -0.2]])
    const want = toFlat(hessian(net((f) => f))(x))
    for (const policy of ['nothing', 'matmuls', 'everything'] as const) {
      const got = toFlat(hessian(net((f) => checkpoint(f, { policy })))(x))
      want.forEach((wv, i) => {
        expect(Math.abs((got[i] ?? Number.NaN) - wv)).toBeLessThan(1e-12)
      })
    }
  })

  it('the Hessian through a checkpoint that outputs a function of two inputs, at every policy', () => {
    const at2 = tensor([0.4, 0.9])
    const other = tensor([1.1, -0.7])
    const base = (a: Value, b: Value) => sum(mul(sin(mul(a, b)), cos(a)))
    const want = toFlat(hessian((a: Value) => base(a, other))(at2))
    for (const [, policy] of policies) {
      const cp = checkpoint((a, b) => mul(sin(mul(a, b)), cos(a)), { policy })
      const got = toFlat(hessian((a: Value) => sum(cp(a, other)))(at2))
      want.forEach((wv, i) => {
        expect(Math.abs((got[i] ?? Number.NaN) - wv)).toBeLessThan(1e-12)
      })
    }
  })

  it('still gives the first derivative (value and gradient) in every policy', () => {
    for (const [, policy] of policies) {
      const cp = checkpoint((v) => sin(mul(v, v)), { policy })
      const g = toFlat(grad((v: Value) => sum(cp(v)))(at))
      Array.from(toFlat(at)).forEach((x, i) => {
        expect(Math.abs((g[i] ?? 0) - 2 * x * Math.cos(x * x))).toBeLessThan(1e-14)
      })
    }
  })
})

describe('a plain function of values stays plain', () => {
  it('add and cos of a tensor are concrete', () => {
    expect(isTraced(add(cos(tensor([0])), 1) as Tensor)).toBe(false)
    expect(toArray(add(tensor([1]), 1))).toEqual([2])
  })
})
