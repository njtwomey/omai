// The Jacobians and Hessians are taken as one batch: `vmap` over the unit vectors runs the function once and each derivative
// rule once for all columns (or rows). That must give the values of one pass per column, bit for bit and with the signs of
// zeros. A gradient through a Jacobian or a Hessian is batched too: the one forward pass is shared between the columns, so
// the outer gradient adds its terms in another order than one pass per column would, and its last bits can differ; those
// are checked against one pass per column, against finite differences and against closed forms. The pins were taken from
// the code before batching (one pass per column) and hold wherever no gradient goes through the Jacobian.

import { describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { toJson } from '../base/index.ts'
import { cholesky } from '../numerics/linalg/index.ts'
import { newton } from '../optim/index.ts'
import {
  add,
  cast,
  cos,
  diagonal,
  exp,
  expandDims,
  eye,
  greater,
  linspace,
  log,
  log1p,
  matmul,
  mul,
  neg,
  ones,
  reshape,
  sigmoid,
  sin,
  sizeOf,
  sliceAxis,
  softplus,
  square,
  stack,
  sub,
  sum,
  tanh,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { checkPrimitive, numericalGradient } from './check.ts'
import { customVjp } from './custom.ts'
import { grad, hessian, jacfwd, jacrev, jvp, vjp } from './transforms.ts'
import { vmap } from './vmap.ts'

const rows = reshape(sin(linspace(0, 9, 48)), [12, 4])
const labels = cast(greater(cos(linspace(0, 7, 12)), 0), 'float64')
const logistic = (w: Value): Value => sum(sub(softplus(matmul(rows, w)), mul(labels, matmul(rows, w))))
const weights = mul(linspace(-0.5, 0.5, 4), 0.3)
// Signed zeros in the point, so a rule that changed the sign of a zero would show.
const mixed = tensor([0, -0, 1, -1, 0.5])
const W = reshape(sin(linspace(0, 7, 20)), [4, 5])
const layer = (x: Value): Value => tanh(matmul(W, x))
const spd = add(matmul(transpose(W), W), eye(5))
const logdet = (x: Value): Value => sum(log(diagonal(cholesky(add(spd, mul(eye(5), expandDims(exp(x), 0)))))))
const cubic = (x: Value): Value => sum(mul(neg(x), mul(x, x)))
const softplusRule = customVjp({
  name: 'softplus-pin',
  forward: (x) => log1p(exp(x)),
  vjp: (g, [x]) => [mul(g, sigmoid(x as Value))],
})

const cases: Record<string, () => Value> = {
  'the Hessian of a logistic loss': () => hessian(logistic)(weights),
  'the same, reverse over reverse': () => hessian(logistic, { mode: 'reverse' })(weights),
  'the Hessian at zero': () => hessian(logistic)(zeros([4])),
  'jacfwd of a layer at signed zeros': () => jacfwd(layer)(mixed),
  'jacrev of a layer at signed zeros': () => jacrev(layer)(mixed),
  'the Hessian of a cubic at signed zeros': () => hessian(cubic)(mixed),
  'the Hessian through a Cholesky factor': () => hessian(logdet)(mul(mixed, 0.3)),
  'jacfwd through a custom rule': () => jacfwd((x: Value) => softplusRule(mul(x, x)))(mixed),
  'Hessians of a batch of points': () => vmap(hessian(logdet))(reshape(linspace(-1, 1, 15), [3, 5])),
  'the tangent of a Hessian': () => jvp(hessian(logdet), mixed, ones([5])).tangent,
  'the gradient of a reverse Jacobian': () => grad((x: Value) => sum(square(jacrev(layer)(x))))(mixed),
  'a Newton run on the logistic loss': () => newton(logistic, zeros([4])).x as Value,
}

// Taken from the per-column code before batching. The three logistic pins were retaken when softplus became one primitive
// with the derivative sigmoid(x) and the slope of sigmoid one kernel (tensor review TB-4 and TB-20, decided): the Hessians
// moved by at most 3.5e-16 relative (one or two units in the last place); the Newton run diverges on separable labels (weights
// of order 1e4), so its last iterate moves far more.
const pins: Record<string, string> = {
  'the Hessian of a logistic loss': '[4, 4] c6dfc7ce59b74662',
  'the same, reverse over reverse': '[4, 4] 2e9f1e0873e4c0ee',
  'the Hessian at zero': '[4, 4] 3d17dace466b28ca',
  'jacfwd of a layer at signed zeros': '[4, 5] a9f1a569c2a79625',
  'jacrev of a layer at signed zeros': '[4, 5] a9f1a569c2a79625',
  'the Hessian of a cubic at signed zeros': '[5, 5] 16131aad62af6593',
  'the Hessian through a Cholesky factor': '[5, 5] 1d124d8f9afa43bb',
  'jacfwd through a custom rule': '[5, 5] 3ab213456d57ff99',
  'Hessians of a batch of points': '[3, 5, 5] c39c20d703f3710b',
  'the tangent of a Hessian': '[5, 5] 2d13bfbfcfc8532b',
  'the gradient of a reverse Jacobian': '[5] 012750d83af8193e',
  'a Newton run on the logistic loss': '[4] 6d1fdc7caf251136',
}

const bitsOf = (v: Value): string =>
  `[${v.shape.join(', ')}] ${hashOf(JSON.stringify(toJson(Float64Array.from(toFlat(v)))))}`

/** Every element, with -0 written out so that a change of sign shows. */
const signed = (v: Value): (number | string)[] => toFlat(v).map((e) => (Object.is(e, -0) ? '-0' : e))

const unit = (n: number, i: number, shape: readonly number[]): Value => reshape(sliceAxis(eye(n), 0, i, i + 1), shape)

/** The Jacobian by one forward pass per column. */
function perColumn(f: (x: Value) => Value, x: Value): Value {
  const n = sizeOf(x.shape)
  const columns = Array.from({ length: n }, (_, i) => reshape(jvp(f, x, unit(n, i, x.shape)).tangent, [-1]))
  return reshape(stack(columns, -1), [...f(x).shape, ...x.shape])
}

/** The Jacobian by one pullback per row. */
function perRow(f: (x: Value) => Value, x: Value): Value {
  const { out, pullback } = vjp(f, x)
  const m = sizeOf(out.shape)
  const rows = Array.from({ length: m }, (_, i) => reshape(pullback(unit(m, i, out.shape)), [-1]))
  return reshape(stack(rows), [...out.shape, ...x.shape])
}

const gram = (m: Value): Value => matmul(m, transpose(m))
const functions: Record<string, readonly [(x: Value) => Value, Value]> = {
  'a layer at signed zeros': [layer, mixed],
  'the gradient of a logistic loss': [grad(logistic), weights],
  'the gradient of a cubic at signed zeros': [grad(cubic), mixed],
  'the gradient of a log-determinant': [grad(logdet), mul(mixed, 0.3)],
  'a custom rule': [(x: Value) => softplusRule(mul(x, x)), mixed],
  'a Gram matrix of a matrix': [gram, reshape(linspace(-1, 1, 6), [2, 3])],
}

describe('Jacobians taken as one batch', () => {
  for (const [name, [f, x]] of Object.entries(functions)) {
    it(`jacfwd equals one forward pass per column: ${name}`, () => {
      expect(signed(jacfwd(f)(x))).toEqual(signed(perColumn(f, x)))
    })
    it(`jacrev equals one pullback per row: ${name}`, () => {
      expect(signed(jacrev(f)(x))).toEqual(signed(perRow(f, x)))
    })
  }
})

/** The largest difference between two values, relative to the largest entry of the second. */
function relativeGap(a: Value, b: Value): number {
  const x = toFlat(a)
  const y = toFlat(b)
  const scale = Math.max(...y.map((v) => Math.abs(v)))
  return Math.max(...x.map((v, i) => Math.abs(v - (y[i] as number)))) / scale
}

describe('gradients through Jacobians and Hessians are batched too', () => {
  const squared = (m: Value): Value => sum(square(m))
  const viaColumns = (f: (x: Value) => Value) => (x: Value) => perColumn(grad(f), x)
  const logisticGradient = grad(logistic) as (w: Value) => Value
  const cases2: Record<string, readonly [(x: Value) => Value, (x: Value) => Value, Value]> = {
    'jacfwd of a layer': [(x) => squared(jacfwd(layer)(x)), (x) => squared(perColumn(layer, x)), mixed],
    'jacrev of a layer': [(x) => squared(jacrev(layer)(x)), (x) => squared(perRow(layer, x)), mixed],
    'the Hessian of a logistic loss': [
      (x) => squared(hessian(logistic)(x)),
      (x) => squared(viaColumns(logistic)(x)),
      weights,
    ],
    'the Hessian through a Cholesky factor': [
      (x) => squared(hessian(logdet)(x)),
      (x) => squared(viaColumns(logdet)(x)),
      mul(mixed, 0.3),
    ],
    'the Hessian of a cubic': [(x) => squared(hessian(cubic)(x)), (x) => squared(viaColumns(cubic)(x)), mixed],
    'a Jacobian of a gradient taken by rows': [
      (x) => squared(jacrev(logisticGradient)(x)),
      (x) => squared(perRow(logisticGradient, x)),
      weights,
    ],
  }
  for (const [name, [batched, columns, x]] of Object.entries(cases2)) {
    it(`agrees with one pass per column to rounding: ${name}`, () => {
      expect(relativeGap(grad(batched)(x), grad(columns)(x))).toBeLessThan(1e-13)
    })
    it(`agrees with finite differences: ${name}`, () => {
      expect(relativeGap(grad(batched)(x), numericalGradient(columns, x))).toBeLessThan(1e-5)
    })
  }

  it('has the closed form of a Hessian of a cubic: d/dx sum (6 x)^2 = 72 x', () => {
    const gradient = toFlat(grad((x: Value) => sum(square(hessian(cubic)(x))))(mixed))
    for (const [i, v] of toFlat(mixed).entries()) expect(gradient[i]).toBeCloseTo(72 * v, 12)
  })

  it('has the closed form of a Jacobian: d/dx sum ((2 x)^2) = 8 x for the Jacobian of x squared', () => {
    const squares = (x: Value): Value => mul(x, x)
    for (const jac of [jacfwd, jacrev]) {
      const gradient = toFlat(grad((x: Value) => sum(square(jac(squares)(x))))(mixed))
      for (const [i, v] of toFlat(mixed).entries()) expect(gradient[i]).toBeCloseTo(8 * v, 12)
    }
  })

  it('passes checkPrimitive: a Hessian differentiated in both modes', () => {
    const h = (x: Value): Value => hessian(logdet)(x)
    expect(checkPrimitive(h, [mul(mixed, 0.3)], { rtol: 1e-4 }).failures).toEqual([])
  })
})

describe('Jacobians and Hessians pinned bit for bit', () => {
  for (const [name, compute] of Object.entries(cases)) {
    it(name, () => {
      expect(bitsOf(compute())).toBe(pins[name])
    })
  }
})
