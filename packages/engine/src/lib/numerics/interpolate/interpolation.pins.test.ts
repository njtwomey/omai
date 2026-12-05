// interp, interp1d and B-spline evaluation pinned bit for bit: values, gradients and tangents. Linear interpolation now
// gathers the data at the ends of each query's interval and a B-spline sums the k + 1 basis functions that are not zero
// at a point, where both used to multiply dense [queries, knots] weights by the data; none of that may move a number. The
// pins were taken from the code before that change. Two pins were taken again afterwards, on purpose: the spline kinds of
// interp1d now evaluate one spline fitted to the data (the last bits of the values move, to the rounding of the solve; see
// interp1d-splines.test.ts for the comparison with scipy and with the cardinal weights), and a NaN query of nearest and
// previous takes the last value, as scipy does.

import { describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../../testing/pins.ts'
import { grad, jvp } from '../../autodiff/index.ts'
import { toJson } from '../../base/index.ts'
import {
  add,
  arange,
  concat,
  cos,
  linspace,
  mul,
  reshape,
  sin,
  stack,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { bspline, interp, interp1d, makeInterpSpline, notAKnot, regularGridInterpolator } from './index.ts'

/** The bits of some values (serialised as typed arrays, so -0 and the non-finite numbers count). */
const bits = (...values: Value[]): string =>
  hashOf(JSON.stringify(toJson(values.map((v) => Float64Array.from(toFlat(v))))))

// Nine uneven knots on about [-1, 3], data of both signs, and queries between, on and beyond the knots.
const knots = add(linspace(-1, 3, 9), mul(sin(mul(arange(9), 1.7)), 0.15))
const data = mul(cos(mul(arange(9), 2.3)), 3)
const queries = concat([linspace(-1.6, 3.7, 23), take(knots, [0, 3, 8])])
const weights = cos(mul(arange(26), 0.9))
// Zeros of both signs, which the dense product turned into +0.
const zeros = mul(data, 0)
const wide = stack([data, sin(mul(arange(9), 0.4))], 1)
// A 9 x 5 grid of values, and points inside it, on its knots and beyond it.
const outer = reshape(mul(cos(mul(arange(45), 0.77)), 2), [9, 5])
const points = stack([linspace(-1.4, 3.4, 12), linspace(-0.3, 2.2, 12)], 1)
const inner = stack([linspace(-0.6, 2.6, 7), linspace(0.1, 1.9, 7)], 1)

/** Every pinned computation, by name. */
function pinned(): Record<string, string> {
  const withNaN = concat([queries, tensor([Number.NaN])])
  const periodic = { period: 4.5 }
  const ends = { left: -2, right: 5 }
  const lin = interp1d(knots, data, { fillValue: 'extrapolate' })
  const line = (q: Value): Value => sum(mul(lin(q), weights))
  const clamped = [...new Array<number>(3).fill(-1), ...toFlat(linspace(-1, 3, 7)), ...new Array<number>(3).fill(3)]
  const coefficients = toFlat(cos(mul(arange(9), 1.3)))
  const out: Record<string, string> = {
    'interp values': bits(interp(withNaN, knots, data), interp(withNaN, knots, data, ends)),
    'interp periodic': bits(interp(withNaN, knots, data, periodic)),
    'interp signed zeros': bits(interp(queries, knots, zeros), interp(queries, knots, zeros, periodic)),
    'interp gradients': bits(
      grad((q: Value) => sum(mul(interp(q, knots, data, ends), weights)))(queries) as Value,
      grad((f: Value) => sum(mul(interp(queries, knots, f, ends), weights)))(data) as Value,
      grad((q: Value) => sum(mul(interp(q, knots, data, periodic), weights)))(queries) as Value,
      grad((f: Value) => sum(mul(interp(queries, knots, f, periodic), weights)))(data) as Value,
    ),
    'interp tangent': bits(
      jvp(([q, f]: Value[]) => interp(q as Value, knots, f as Value), [queries, data], [weights, cos(arange(9))])
        .tangent as Value,
    ),
    'interp1d linear': bits(lin(withNaN), interp1d(knots, wide, { fillValue: 'extrapolate' })(withNaN)),
    'interp1d linear gradients': bits(
      grad(line)(queries) as Value,
      grad((y: Value) => sum(mul(interp1d(knots, y, { fillValue: 'extrapolate' })(queries), weights)))(data) as Value,
      grad((y: Value) =>
        sum(
          mul(interp1d(knots, y, { fillValue: 'extrapolate' })(queries), reshape(concat([weights, weights]), [26, 2])),
        ),
      )(wide) as Value,
    ),
    'interp1d steps': bits(
      ...(['nearest', 'previous', 'next'] as const).map((kind) =>
        interp1d(knots, data, { kind, boundsError: false })(withNaN),
      ),
      interp1d(knots, zeros, { kind: 'nearest', boundsError: false })(queries),
      grad((y: Value) => sum(mul(interp1d(knots, y, { kind: 'next', boundsError: false })(queries), weights)))(
        data,
      ) as Value,
    ),
    'interp1d splines': bits(
      ...(['zero', 'slinear', 'quadratic', 'cubic'] as const).map((kind) =>
        interp1d(knots, data, { kind, fillValue: 'extrapolate' })(queries),
      ),
    ),
    'bspline values': bits(
      ...[0, 1, 2, 3, 4, 5].map((k) => bspline(notAKnot(knots, k), take(data, arange(9)), k).evaluate(withNaN)),
      bspline(clamped, coefficients, 3, false).evaluate(withNaN),
      bspline(clamped, stack([tensor(coefficients), data], 1), 3).evaluate(queries),
    ),
    'bspline calculus': bits(
      bspline(clamped, coefficients, 3).evaluate(queries, 1),
      bspline(clamped, coefficients, 3).evaluate(queries, 2),
      bspline(clamped, coefficients, 3).evaluate(queries, -1),
      bspline(clamped, coefficients, 3).integrate(-0.5, 2.5),
    ),
    'regular grid': bits(
      ...(['linear', 'nearest'] as const).flatMap((method) => {
        const axes = [knots, linspace(0, 2, 5)]
        const surface = regularGridInterpolator(axes, outer, { method, boundsError: false })
        const ahead = regularGridInterpolator(axes, outer, { method, boundsError: false, fillValue: null })
        return [surface(points), ahead(points), surface(take(points, 3))]
      }),
      grad((p: Value) => sum(regularGridInterpolator([knots, linspace(0, 2, 5)], outer)(p)))(inner) as Value,
      grad((v: Value) => sum(regularGridInterpolator([knots, linspace(0, 2, 5)], v)(inner)))(outer) as Value,
    ),
    makeInterpSpline: bits(
      ...[1, 2, 3, 5].map((k) => makeInterpSpline(knots, data, k).evaluate(queries)),
      makeInterpSpline(knots, data).evaluate(queries, 1),
    ),
  }
  return out
}

const PINS: Record<string, string> = {
  'interp values': '6f1417a5ee27e8fb',
  'interp periodic': 'd308cfa1f93df413',
  'interp signed zeros': '13dda9af56ca1ed7',
  'interp gradients': 'd0651e9f2d84e6a7',
  'interp tangent': '3d8ba6b759f91815',
  'interp1d linear': '938b9af79532a387',
  'interp1d linear gradients': 'd90767c17f2b283f',
  'interp1d steps': 'e49ef0f3da25f46b',
  'interp1d splines': '0210d26c6e02df16',
  'bspline values': '63c66bdc8ee32f8a',
  'bspline calculus': '8bab8c7e9dee1fea',
  'regular grid': '15e53519fed2022d',
  makeInterpSpline: 'b016e97d401243b9',
}

describe.skipIf(!bitExact)('interpolation pinned bit for bit', () => {
  it('values, gradients and tangents of interp, interp1d, regular grids and B-splines', () => {
    expect(pinned()).toEqual(PINS)
  })
})
