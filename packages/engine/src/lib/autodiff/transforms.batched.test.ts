// The Jacobians and Hessians are taken as one batch: `vmap` over the unit vectors runs the function once and each derivative
// rule once for all columns (or rows). That must give the values of one pass per column, bit for bit and with the signs of
// zeros, and inside a reverse-mode transform, where sharing the forward pass would reorder the outer gradient's sums, the
// columns are still taken one at a time. The pins were taken from the code before batching (one pass per column).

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
  'the gradient of a Hessian': () => grad((x: Value) => sum(hessian(logdet)(x)))(mixed),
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
  'the gradient of a Hessian': '[5] 2e0ba2960a9a0b86',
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

  it('takes the columns one at a time inside a gradient, as before', () => {
    const viaColumns = grad((x: Value) => sum(square(perColumn(layer, x))))(mixed)
    expect(signed(grad((x: Value) => sum(square(jacfwd(layer)(x))))(mixed))).toEqual(signed(viaColumns))
    const viaRows = grad((x: Value) => sum(square(perRow(layer, x))))(mixed)
    expect(signed(grad((x: Value) => sum(square(jacrev(layer)(x))))(mixed))).toEqual(signed(viaRows))
  })
})

describe('Jacobians and Hessians pinned bit for bit', () => {
  for (const [name, compute] of Object.entries(cases)) {
    it(name, () => {
      expect(bitsOf(compute())).toBe(pins[name])
    })
  }
})
