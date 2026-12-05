import { describe, expect, it } from 'vitest'
import { bitExact } from '../../testing/pins.ts'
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
  softplus,
  square,
  sub,
  sum,
  tanh,
  tensor,
  toArray,
  toFlat,
  treeFlatten,
  type Value,
} from '../tensor/index.ts'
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

// The reverse sweep visits the nodes in one depth-first order and adds the cotangents of a value in the order its
// consumers come in that sweep. These gradients were computed before the sweep's bookkeeping changed (a mark on each node
// instead of a set, integer slots instead of a map) and must stay the same bits: the order of the additions shows in the
// last bits where a value has several consumers, and in the sign of a zero.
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

const PINNED_CASES: Record<string, () => number[]> = {
  'scalar chain, two leaves, many consumers': () => flat(grad(scalarChain)({ a: tensor(0.7), b: tensor(-1.3) })),
  'three consumers whose sum depends on the order': () =>
    flat(grad((x: Value) => add(add(mul(x, 1e16), mul(x, 1)), mul(x, -1e16)))(tensor(2))),
  'a small MLP': () => flat(grad(mlpLoss)(MLP_PARAMS)),
  'a logistic GLM': () => flat(grad(logisticLoss)(tensor([0.3, -0.4, 0.1]))),
  'nested grad (reverse over reverse)': () =>
    flat(grad((x: Value) => sum(mul(grad(smooth)(x), linspace(1, 2, 6))))(POINT)),
  'hessian, forward over reverse': () => flat(hessian(smooth)(POINT)),
  'hessian, reverse over reverse': () => flat(hessian(smooth, { mode: 'reverse' })(POINT)),
  'jacrev inside grad (one pullback per row)': () => flat(grad((x: Value) => sum(square(jacrev(curve)(x))))(POINT)),
  'per-example gradients (vmap of grad)': () => flat(vmap(grad(smooth))(reshape(linspace(-1, 1, 12), [4, 3]))),
  'checkpoint, nothing saved': () => flat(grad((x: Value) => sum(checkpoint(block)(mul(x, x))))(POINT)),
  'checkpoint, everything saved': () =>
    flat(grad((x: Value) => sum(checkpoint(block, { policy: 'everything' })(mul(x, x))))(POINT)),
  customVjp: () => flat(grad((x: Value) => sum(mul(softplusVjp(x), x)))(POINT)),
  'customVjp in forward mode (its rule transposed)': () =>
    flat(jvp((x: Value) => softplusVjp(mul(x, x)), POINT, linspace(1, -1, 6)).tangent),
  'customJvp (its rule transposed by a pullback)': () => flat(grad((x: Value) => sum(mul(softplusJvp(x), x)))(POINT)),
  'a primitive with two results': () =>
    flat(
      grad((x: Value) => {
        const [s, c] = bind(sincosPrimitive, [x], null) as [Value, Value]
        return sum(add(mul(s, s), mul(c, sin(s))))
      })(POINT),
    ),
  'only one of two results used': () =>
    flat(grad((x: Value) => sum(mul(bind(sincosPrimitive, [x], null)[1] as Value, x)))(POINT)),
  'signed zero and NaN cotangents': () => {
    const { pullback } = vjp((x: Value) => add(mul(x, 3), mul(x, x)), tensor([2, -2, 0, -0, 1.5, -1]))
    return flat(pullback(tensor([-0, -0, -0, 0, Number.NaN, -0])))
  },
  'one output returned twice': () => {
    const { pullback } = vjp(
      (x: Value) => {
        const y = mul(x, x)
        return [y, y, sin(x)]
      },
      tensor([0.5, -0.25]),
    )
    return flat(pullback([tensor([1e16, -0]), tensor([1, -0]), tensor([-1e16, 0])]))
  },
  'backward to an intermediate, an unused leaf and a repeated leaf': () => {
    const trace = reverseTrace(1)
    const x = trace.leafOf(tensor([0.5, 2]))
    const unused = trace.leafOf(tensor(3))
    const mid = sin(x) as ReverseValue
    const y = sum(mul(mid, mul(x, x))) as ReverseValue
    return backward([y], [tensor(1)], [x, mid, unused, x]).flatMap((g) => toFlat(g))
  },
}

// Each value written as JavaScript reads it back exactly, with the sign of a zero kept.
const exact = (xs: readonly number[]): string[] => xs.map((x) => (Object.is(x, -0) ? '-0' : String(x)))

// Computed before the change of bookkeeping (main at 837379a92).
const PINNED: Record<string, readonly string[]> = {
  'scalar chain, two leaves, many consumers': ['0.342571224790031', '0.46116519912543064'],
  'three consumers whose sum depends on the order': ['0'],
  'a small MLP': [
    '-0.062388759172014696',
    '-0.08508730333387302',
    '-0.011301196087783055',
    '0.10601469952746831',
    '-0.018534998640418077',
    '-0.16971821446382718',
    '0.3211122105247594',
    '0.4035368731451854',
    '0.09129503738606996',
    '-0.3632479911167419',
    '0.07228310816599623',
    '0.16692273562771343',
    '0.026823207952187983',
    '-0.20419511673402313',
    '-0.1854570372181104',
    '-0.09026959390207062',
    '-0.0409553796746424',
    '-0.019969120761080594',
    '0.31959713399890055',
    '0.4319109711647784',
    '0.3511167617706463',
    '0.36816005827864196',
    '0.33347947752276363',
    '0.23405304322562923',
    '0.27384458556968583',
    '0.08111320978822997',
  ],
  // softplus is one primitive with the derivative sigmoid(x) since the tensor review (TB-4, decided): the last entry moved by
  // one unit in the last place.
  'a logistic GLM': ['3.549517796114456', '3.8711455216039434', '3.9382109646382304'],
  'nested grad (reverse over reverse)': [
    '0.6058505236400636',
    '0.982928921117149',
    '1.1262206198491098',
    '0.7653140597547838',
    '-0.28275778929525486',
    '-1.9624417461094272',
  ],
  'hessian, forward over reverse': [
    '0.6058505236400636',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.819107434264291',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.8044432998922212',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.47832128734673984',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '-0.1570876607195859',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '-0.9812208730547136',
  ],
  'hessian, reverse over reverse': [
    '0.6058505236400636',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.819107434264291',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.8044432998922212',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0.47832128734673984',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '-0.1570876607195859',
    '0',
    '0',
    '0',
    '0',
    '0',
    '0',
    '-0.9812208730547136',
  ],
  'jacrev inside grad (one pullback per row)': [
    '0.09398297793441668',
    '0.28739396287775',
    '1.050762700423253',
    '0.5322750077212627',
    '-1.772547205143204',
    '-0.23150185300908196',
  ],
  'per-example gradients (vmap of grad)': [
    '0.21325268154726096',
    '0.36346219364846416',
    '0.5171891898268819',
    '0.6690039699309014',
    '0.8129235698128381',
    '0.9425750902087441',
    '1.0513926525936241',
    '1.1328443819719296',
    '1.180684261852734',
    '1.1892221684098048',
    '1.1536039293247926',
    '1.0700919323785096',
  ],
  'checkpoint, nothing saved': [
    '2.538339761007064',
    '-2.112883364831911',
    '-1.0132079920294295',
    '0.31319402321584916',
    '2.043988149918869',
    '0.03266525627210248',
  ],
  'checkpoint, everything saved': [
    '2.538339761007064',
    '-2.112883364831911',
    '-1.0132079920294295',
    '0.31319402321584916',
    '2.043988149918869',
    '0.03266525627210248',
  ],
  customVjp: [
    '-0.07222500772678206',
    '0.06201582597267197',
    '0.35249031644493345',
    '0.8515715245910946',
    '1.5709174894031745',
    '2.473553907813737',
  ],
  'customVjp in forward mode (its rule transposed)': [
    '-2.7139516053026718',
    '-0.8110677998564294',
    '-0.08638638152889047',
    '-0.030337485762439585',
    '-0.5208894031681959',
    '-2.0667794851766836',
  ],
  'customJvp (its rule transposed by a pullback)': [
    '-0.07222500772678206',
    '0.06201582597267197',
    '0.35249031644493345',
    '0.8515715245910946',
    '1.5709174894031745',
    '2.473553907813737',
  ],
  'a primitive with two results': [
    '-0.9764163131076822',
    '-1.3049016394106596',
    '-0.08036173338247972',
    '1.2400434971554035',
    '1.0662851359686822',
    '-0.11496797414023419',
  ],
  'only one of two results used': [
    '-1.4255052782383788',
    '-0.19106164008602144',
    '0.765293657079425',
    '0.9663553580650023',
    '0.3138898062181043',
    '-0.8709084117992142',
  ],
  'signed zero and NaN cotangents': ['-0', '0', '-0', '0', 'NaN', '0'],
  'one output returned twice': ['1224174381096272', '0'],
  'backward to an intermediate, an unused leaf and a repeated leaf': [
    '0.6988211790767962',
    '1.9726023611141572',
    '0.25',
    '4',
    '0',
    '0.6988211790767962',
    '1.9726023611141572',
  ],
}

// The 'jacrev inside grad' pin was retaken when gradients through jacfwd, jacrev and hessian were batched inside reverse mode too (a decided
// last-bit change, 2026-11-28: up to 3e-15 relative to the largest entry); every other pin here is from the code before the sweep change.
describe.skipIf(!bitExact)('the reverse sweep keeps its order of nodes and of additions', () => {
  it.each(Object.keys(PINNED_CASES))('%s: the same bits as before', (name) => {
    const run = PINNED_CASES[name] as () => number[]
    expect(exact(run())).toEqual(PINNED[name])
  })

  it('a repeated pullback gives the same bits every time', () => {
    const { pullback } = vjp(scalarChain, { a: tensor(0.7), b: tensor(-1.3) })
    const first = exact(flat(pullback(tensor(1))))
    expect(exact(flat(pullback(tensor(1))))).toEqual(first)
    expect(exact(flat(pullback(tensor(-0.5))))).toEqual(exact(flat(pullback(tensor(-0.5)))))
    expect(first).toEqual(PINNED['scalar chain, two leaves, many consumers'])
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
    expect(exact(pullback([tensor(1)]).flatMap((g) => toFlat(g)))).toEqual(
      PINNED['scalar chain, two leaves, many consumers'],
    )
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
