import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import {
  add,
  bind1,
  cast,
  cos,
  definePrimitive,
  exp,
  floor,
  log1p,
  type MaybeZero,
  matmul,
  mul,
  primalOf,
  round,
  sigmoid,
  sin,
  stack,
  sum,
  swapaxes,
  type Tensor,
  tanh,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { checkPrimitive } from './check.ts'
import { checkpoint, customJvp, customVjp, stopGradient, straightThrough } from './custom.ts'
import { grad, hessian, jacfwd, jvp, linearize, valueAndGrad, vjp } from './transforms.ts'
import { vmap } from './vmap.ts'

const rand = (shape: readonly number[], seed: number): Tensor => normal(key(seed), shape) as Tensor

function expectClose(got: Value, want: Value, tol = 1e-10): void {
  expect(got.shape).toEqual(want.shape)
  const g = toFlat(got)
  const w = toFlat(want)
  for (let i = 0; i < w.length; i++) expect(Math.abs((g[i] ?? 0) - (w[i] ?? 0))).toBeLessThanOrEqual(tol)
}

describe('customJvp', () => {
  // A logistic function whose rule uses the output, as a library would for stability.
  const logistic = customJvp({
    name: 'logisticTest',
    forward: (x) => sigmoid(x),
    jvp: (_xs, [t], out) => (t === null || t === undefined ? null : mul(t, mul(out, add(mul(out, -1), 1)))),
  })

  it('reads a rule that returns null (a zero tangent) as a zero derivative in both modes', () => {
    const constant = customJvp({ name: 'zeroRuleTest', forward: (x) => mul(x, 2), jvp: () => null })
    const x = tensor([1, 2])
    expect(toArray(grad((v: Value) => sum(constant(v)))(x))).toEqual([0, 0])
    expect(toArray(jvp(constant, x, tensor([1, 1])).tangent)).toEqual([0, 0])
  })

  it('passes the conformance check in both modes, from a single forward rule', () => {
    expect(checkPrimitive(logistic, [tensor([-1.5, 0.2, 2])]).failures).toEqual([])
  })

  it('gives higher derivatives by nesting', () => {
    const want = hessian((x: Value) => sum(sigmoid(x)))(tensor([0.3, -0.4]))
    expectClose(hessian((x: Value) => sum(logistic(x)))(tensor([0.3, -0.4])), want)
  })

  it('transposes rules with several inputs, ignoring integer inputs', () => {
    const scaled = customJvp({
      name: 'scaledTest',
      forward: (x, y, k) => mul(mul(x, y), cast(k as Value, 'float64')),
      jvp: ([x, y, k], [tx, ty]) => {
        const kf = cast(k as Value, 'float64')
        const a: MaybeZero = tx === null || tx === undefined ? null : mul(mul(tx, y as Value), kf)
        const b: MaybeZero = ty === null || ty === undefined ? null : mul(mul(x as Value, ty), kf)
        return a === null ? b : b === null ? a : add(a, b)
      },
    })
    const k = tensor([3], { dtype: 'int32' })
    expect(checkPrimitive((x, y) => scaled(x, y, k), [tensor([1, 2]), tensor([0.5, -1])]).failures).toEqual([])
  })
})

describe('checkpoint', () => {
  const w = rand([3, 3], 1)
  const block = (x: Value): Value => tanh(matmul(sin(x), w))

  it('leaves values and derivatives unchanged under every policy', () => {
    const x = rand([2, 3], 2)
    const want = grad((v: Value) => sum(block(block(v))))(x)
    for (const policy of ['nothing', 'matmuls', 'everything'] as const) {
      const c = checkpoint(block, { policy })
      expectClose(c(x), block(x), 0)
      expectClose(grad((v: Value) => sum(c(c(v))))(x), want)
      expect(checkPrimitive(c, [x]).failures).toEqual([])
    }
  })

  it('recomputes the forward pass in the backward pass, except what the policy saves', () => {
    let calls = 0
    const counted = definePrimitive<null>({
      name: 'counted',
      abstractEval: ([v]) => [v as NonNullable<typeof v>],
      impl: ([v]) => {
        calls += 1
        return [(v as Tensor).backend.map(v as Tensor, Math.sin, 'float64')]
      },
      jvp: () => [null],
      vjp: ([g], [v]) => [g === null || g === undefined ? null : mul(g, cos(v as Value))],
    })
    const f = (x: Value): Value => mul(bind1(counted, [x], null), x)
    const x = tensor([0.1, 0.2])
    const run = (policy: 'nothing' | 'everything'): number => {
      calls = 0
      grad((v: Value) => sum(checkpoint(f, { policy })(v)))(x)
      return calls
    }
    expect(run('nothing')).toBe(2)
    expect(run('everything')).toBe(1)
    expect(run('nothing')).toBe(2)
    const byPredicate = checkpoint(f, { policy: (p) => p === counted })
    calls = 0
    grad((v: Value) => sum(byPredicate(v)))(x)
    expect(calls).toBe(1)
  })

  it('works in forward mode, under vmap and with integer inputs', () => {
    const x = rand([3], 3)
    const t = rand([3], 4)
    const c = checkpoint(block)
    expectClose(jvp(c, x, t).tangent, jvp(block, x, t).tangent)
    const xs = rand([4, 3], 5)
    expectClose(vmap(grad((v: Value) => sum(c(v))))(xs), vmap(grad((v: Value) => sum(block(v))))(xs))
    const shift = checkpoint((v, n) => add(v, cast(n as Value, 'float64')))
    expect(toArray(grad((v: Value) => sum(shift(v, tensor([2], { dtype: 'int32' }))))(tensor([1])))).toEqual([1])
  })

  it('lets the checkpointed function read concrete values', () => {
    const adaptive = checkpoint((v) => mul(v, Math.ceil(toFlat(primalOf(v))[0] ?? 0)))
    expect(toArray(grad((v: Value) => sum(adaptive(v)))(tensor([1.5])))).toEqual([2])
  })
})

describe('straightThrough', () => {
  it('has the value of the function and the derivative of the identity', () => {
    const q = straightThrough((v) => mul(round(mul(v, 4)), 0.25))
    const x = tensor([0.1, 0.33, -0.6])
    expect(toArray(q(x))).toEqual([0, 0.25, -0.5])
    const { value, grad: g } = valueAndGrad((v: Value) => sum(mul(q(v), v)))(x)
    expect(toArray(value)).toBeCloseTo(0.25 * 0.33 + 0.5 * 0.6)
    // d/dv [q(v) v] with dq/dv = 1: q(v) + v
    expectClose(g, add(q(x), x))
    expect(toArray(jvp(straightThrough(floor), tensor(1.7), tensor(3)).tangent)).toBe(3)
  })
})

describe('customVjp', () => {
  // softplus with the stable derivative sigmoid(x); the forward pass is the naive formula
  const reverseOnly = customVjp({
    name: 'softplusTest',
    forward: (x) => log1p(exp(x)),
    vjp: (g, [x]) => [mul(g, sigmoid(x as Value))],
  })
  const both = customVjp({
    name: 'softplusTest',
    forward: (x) => log1p(exp(x)),
    vjp: (g, [x]) => [mul(g, sigmoid(x as Value))],
    jvp: ([x], [t]) => (t === null || t === undefined ? null : mul(t, sigmoid(x as Value))),
  })
  const x = tensor([-2, 0, 1.5])

  it('replaces differentiation through the forward pass by the rule, in reverse mode, under vmap and with a jvp rule', () => {
    const want = sigmoid(x)
    expectClose(reverseOnly(x), log1p(exp(x)), 0)
    expectClose(grad((v: Value) => sum(reverseOnly(v)))(x), want)
    expectClose(
      vmap(grad((v: Value) => sum(reverseOnly(v))))(
        tensor([
          [-2, 0],
          [1.5, 3],
        ]),
      ),
      sigmoid(
        tensor([
          [-2, 0],
          [1.5, 3],
        ]),
      ),
    )
    // with a forward rule too, both modes agree and the rule nests (second derivative sigmoid')
    expectClose(jvp(both, x, tensor([1, 2, 3])).tangent, mul(want, tensor([1, 2, 3])))
    expectClose(jacfwd(both)(tensor([0.3, -0.4])), jacfwd((v: Value) => log1p(exp(v)))(tensor([0.3, -0.4])))
    expect(checkPrimitive(both, [x], { order: 2 }).failures).toEqual([])
    // a zero cotangent gives zero inputs without calling the rule
    expect(toArray(vjp(reverseOnly, x).pullback(tensor([0, 0, 0])))).toEqual([0, 0, 0])
  })

  it('derives the forward mode from the reverse rule when it has no jvp rule, and stopGradient is the identity with a zero derivative', () => {
    // The forward mode is the transpose of the reverse rule (see custom.derived.test.ts), here sigmoid(x) t.
    expectClose(jvp(reverseOnly, x, tensor([1, 1, 1])).tangent, sigmoid(x))
    expectClose(stopGradient(x), x, 0)
    expect(toArray(grad((v: Value) => sum(stopGradient(v)))(x))).toEqual([0, 0, 0])
    expect(toArray(jvp(stopGradient, x, tensor([1, 1, 1])).tangent)).toEqual([0, 0, 0])
    // d/dx [x * stopGradient(x)] = stopGradient(x): the second factor is a constant
    expectClose(grad((v: Value) => sum(mul(v, stopGradient(v))))(x), x)
    const { out, tangentAt } = linearize((v: Value) => mul(v, v), tensor([3, -1]))
    expect([toArray(out), toArray(tangentAt(tensor([1, 2])))]).toEqual([
      [9, 1],
      [6, -4],
    ])
  })
})

// Printed from the engine before custom-rule functions had a batch rule (vmap looped over the examples); a customVjp and a
// customJvp of the same function gave the same values.
const UNDER_VMAP = {
  values: [4.212911373673128, 2.948661423183221, 1.568095548536588, 4.173298780924022],
  perExample: [
    0.2687149226718748, -0.8489733739692412, 1.8004990217606296, 2.1328485078750115, -0.4579794254619165,
    0.06679011795866308, -0.8020532520615175, 0.43357574606249405, 0.14207999586956202, 0.4945944041212124,
    -2.5744468052985368, 0.7502601055951177,
  ],
  shared: [2.0941045826065814, -3.4478238586672, 2.7596292411839727],
  batched: [
    0.16122895360312486, -0.4075072195052358, 0.9902744619683463, 0.21328485078750117, -0.3663835403695332,
    0.5877530380362351, 0.09624639024738209, -0.17343029842499763, 0.6251519818260729, 0.16957522427012997,
    -0.5148893610597074, 0.8252861161546295,
  ],
  tangent: [-3.2297308470272372, 1.1500995389925155, -0.07698175580609137, -5.404559312070979],
}

// vmap of a function with a custom rule runs its forward function and its rules once for the whole batch, through vmap of
// them (autodiff review AT-9), with the values the per-example loop gave.
describe('custom rules under vmap', () => {
  const xs = tensor([
    [0.5, -1.25, 2],
    [3, -0.75, 0.125],
    [-2.5, 1.5, 0.25],
    [0.875, -3, 1],
  ])
  const w = tensor([0.3, -0.6, 1.1])
  const softplusDot = (x: Value, v: Value): Value => sum(log1p(exp(mul(x, v))))
  let calls = 0
  const byVjp = customVjp({
    name: 'softplusDot',
    forward: (x, v) => {
      calls += 1
      return softplusDot(x, v)
    },
    vjp: (g, [x, v]) => {
      const s = mul(g, sigmoid(mul(x as Value, v as Value)))
      return [mul(s, v as Value), mul(s, x as Value)]
    },
  })
  const byJvp = customJvp({
    name: 'softplusDotJ',
    forward: (x, v) => {
      calls += 1
      return softplusDot(x, v)
    },
    jvp: ([x, v], [tx, tv]) => {
      const s = sigmoid(mul(x as Value, v as Value))
      const a = tx === null || tx === undefined ? null : sum(mul(mul(s, v as Value), tx))
      const b = tv === null || tv === undefined ? null : sum(mul(mul(s, x as Value), tv))
      return a === null ? b : b === null ? a : add(a, b)
    },
  })

  it.each([
    ['customVjp', byVjp],
    ['customJvp', byJvp],
  ] as const)('%s: one forward call for the batch, the values and derivatives of the loop', (_name, f) => {
    calls = 0
    expect(Array.from(toFlat(vmap(f, [0, null])(xs, w)))).toEqual(UNDER_VMAP.values)
    expect(calls).toBe(1)
    expect(Array.from(toFlat(vmap((x: Value) => grad((v: Value) => f(x, v))(w))(xs)))).toEqual(UNDER_VMAP.perExample)
    expect(Array.from(toFlat(grad((v: Value) => sum(vmap(f, [0, null])(xs, v)))(w)))).toEqual(UNDER_VMAP.shared)
    expect(Array.from(toFlat(grad((m: Value) => sum(vmap(f, [0, null])(m, w)))(xs)))).toEqual(UNDER_VMAP.batched)
    const tangent = jvp((v: Value) => vmap(f, [0, null])(xs, v), w, tensor([1, 2, -1])).tangent
    expect(Array.from(toFlat(tangent))).toEqual(UNDER_VMAP.tangent)
  })

  it('nests, keeps the batch axis where it was asked for, and maps an empty batch', () => {
    const grid = stack([xs, mul(xs, 2)])
    const nested = vmap(vmap(byVjp, [0, null]), [0, null])(grid, w)
    expect(nested.shape).toEqual([2, 4])
    expect(Array.from(toFlat(nested)).slice(0, 4)).toEqual(UNDER_VMAP.values)
    const columns = vmap(byVjp, [1, null])(swapaxes(xs, 0, 1), w)
    expect(Array.from(toFlat(columns))).toEqual(UNDER_VMAP.values)
    expect(vmap(byVjp, [0, null])(zeros([0, 3]), w).shape).toEqual([0])
  })

  it('maps a forward function that reads concrete values by a loop, as before', () => {
    // A kernel on plain numbers cannot be traced as a batch: vmap of the forward function loops over the examples.
    const kernel = customVjp({
      name: 'sumOfSquaresKernel',
      forward: (x) => tensor(Array.from(toFlat(primalOf(x))).reduce((s, v) => s + v * v, 0)),
      vjp: (g, [x]) => [mul(mul(g, 2), x as Value)],
    })
    expect(toArray(vmap(kernel)(xs))).toEqual([
      0.25 + 1.5625 + 4,
      9 + 0.5625 + 0.015625,
      6.25 + 2.25 + 0.0625,
      0.765625 + 9 + 1,
    ])
    expect(toArray(grad((m: Value) => sum(vmap(kernel)(m)))(xs))).toEqual(toArray(mul(xs, 2)))
  })

  it('still refuses a forward function that closes over the batched value', () => {
    const f = (x: Value): Value => customVjp({ name: 'closesOver', forward: (v) => mul(v, x), vjp: (g) => [g] })(x)
    expect(() => vmap(f)(xs)).toThrow(/closes over a value/)
  })
})
