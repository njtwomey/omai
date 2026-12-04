// interp1d with a spline kind fits one spline to the data (a banded collocation solve) and evaluates it, where it used to fit n
// cardinal splines to an n x n identity and multiply their weights by the data; makeInterpSpline solves the collocation
// system in band storage. References: scipy.interpolate.interp1d (1.18) for the values, the dense solve for the bits.

import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import {
  arange,
  eye,
  linspace,
  matmul,
  mul,
  reshape,
  sin,
  sum,
  swapaxes,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { solve } from '../linalg/index.ts'
import { bspline, cubicSpline, interp, interp1d, makeInterpSpline, notAKnot } from './index.ts'

const x = [0.0, 0.4, 1.1, 1.5, 2.6, 3.0, 4.2, 4.5, 5.9, 6.3, 7.4, 8.0]
const y0 = [0.3, -1.2, 0.8, 2.5, 1.1, -0.7, 0.2, 1.9, -2.1, 0.5, 1.4, -0.3]
const y1 = [10.0, 9.1, 7.7, 8.2, 6.6, 7.9, 5.4, 4.8, 6.1, 3.3, 2.9, 4.0]
const y = tensor(y0.map((v, i) => [v, y1[i] as number]))

// scipy.interpolate.interp1d(x, y, axis=0, kind=...) at the queries: the kinds that extend their end pieces beyond the data
// (fill_value='extrapolate'), and 'zero' inside the data range only.
const scipy: Record<string, { readonly q: number[]; readonly v: number[][] }> = {
  zero: {
    q: [0, 0.17, 0.4, 1, 2.2, 3, 3.7, 4.49, 5, 6.9, 7.99, 8],
    v: [
      [0.3, 10],
      [0.3, 10],
      [-1.2, 9.1],
      [-1.2, 9.1],
      [2.5, 8.2],
      [-0.7, 7.9],
      [-0.7, 7.9],
      [0.2, 5.4],
      [1.9, 4.8],
      [0.5, 3.3],
      [1.4, 2.9],
      [-0.3, 4],
    ],
  },
  slinear: {
    q: [0, 0.17, 0.4, 1, 2.2, 3, 3.7, 4.49, 5, 6.9, 7.99, 8, -0.3, 8.6],
    v: [
      [0.3, 10],
      [-0.3375, 9.617500000000001],
      [-1.2, 9.1],
      [0.5142857142857141, 7.8999999999999995],
      [1.609090909090909, 7.181818181818181],
      [-0.7, 7.9],
      [-0.17499999999999993, 6.441666666666667],
      [1.8433333333333344, 4.819999999999999],
      [0.4714285714285717, 5.264285714285713],
      [0.990909090909091, 3.0818181818181816],
      [-0.2716666666666672, 3.981666666666667],
      [-0.3, 4],
      [1.425, 10.675],
      [-2, 5.1],
    ],
  },
  quadratic: {
    q: [0, 0.17, 0.4, 1, 2.2, 3, 3.7, 4.49, 5, 6.9, 7.99, 8, -0.3, 8.6],
    v: [
      [0.3, 10],
      [-0.6112812893098114, 9.640770270112172],
      [-1.2, 9.1],
      [0.3601245297221075, 7.716005145551143],
      [2.4556717201223046, 6.679408022765529],
      [-0.7000000000000002, 7.9],
      [-1.5188140910219188, 6.987666738273113],
      [1.8609756141017102, 4.809922272456388],
      [1.3966966544902, 5.394293932744836],
      [1.9975568712855425, 2.1422561810468954],
      [-0.2628798524980336, 3.979961857936649],
      [-0.3, 4],
      [2.8954365922010328, 10.55001900962771],
      [-3.072289186680744, 5.308044455188665],
    ],
  },
  cubic: {
    q: [0, 0.17, 0.4, 1, 2.2, 3, 3.7, 4.49, 5, 6.9, 7.99, 8, -0.3, 8.6],
    v: [
      [0.3, 10],
      [-0.6816615780190995, 9.721583120476648],
      [-1.1999999999999997, 9.1],
      [0.3342569353707409, 7.699960725526225],
      [2.519619149900817, 6.780816671682929],
      [-0.7, 7.900000000000001],
      [-1.636813796896595, 7.168341128948698],
      [1.8643871402574366, 4.805451297546048],
      [1.0131209555046092, 5.697864072369649],
      [2.2154613165547885, 1.9113426593022427],
      [-0.27652360095993855, 3.997693554340402],
      [-0.3, 4],
      [3.5701317105893566, 9.809353009623967],
      [-0.6351395751068845, 2.1023740721349],
    ],
  },
  quintic: {
    q: [0, 0.17, 0.4, 1, 2.2, 3, 3.7, 4.49, 5, 6.9, 7.99, 8, -0.3, 8.6],
    v: [
      [0.3, 10],
      [-0.6165955559937929, 10.177464434839852],
      [-1.2, 9.100000000000001],
      [0.32054515660444094, 7.568678033022173],
      [2.5817765966673027, 6.6475076592510645],
      [-0.7, 7.9],
      [-2.0782842078393045, 7.527757947892037],
      [1.8593299013038973, 4.8048096532913975],
      [1.5212830262967076, 5.734858942630425],
      [4.45478077660289, 0.27694055150382507],
      [-0.5036006276521157, 4.160411031845374],
      [-0.3, 4],
      [2.633603565275118, 3.6556527110641133],
      [57.56847911863658, -39.230865044102515],
    ],
  },
}

const rows = (v: Value, width: number): number[][] => {
  const flat = Array.from(toFlat(v))
  return flat.length === 0
    ? []
    : Array.from({ length: flat.length / width }, (_, r) => flat.slice(r * width, (r + 1) * width))
}

describe('interp1d spline kinds', () => {
  it.each(['zero', 'slinear', 'quadratic', 'cubic', 'quintic'] as const)('%s matches scipy at 1e-12', (kind) => {
    const ref = scipy[kind] as { readonly q: number[]; readonly v: number[][] }
    const f = interp1d(x, y, { kind, fillValue: 'extrapolate' })
    const got = rows(f(ref.q), 2)
    expect(got).toHaveLength(ref.q.length)
    for (const [r, want] of ref.v.entries())
      for (const [c, w] of want.entries()) {
        expect(Math.abs((got[r]?.[c] ?? Number.NaN) - w)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(w)))
      }
  })

  it('is the cardinal weights times the data, to rounding', () => {
    for (const [kind, degree] of [
      ['slinear', 1],
      ['quadratic', 2],
      ['cubic', 3],
      ['quintic', 5],
    ] as const) {
      const q = linspace(0, 8, 41)
      const weights = makeInterpSpline(x, eye(x.length), degree).evaluate(q)
      const want = toFlat(matmul(weights, y))
      const got = toFlat(interp1d(x, y, { kind })(q))
      expect(got).toHaveLength(want.length)
      for (const [i, w] of want.entries())
        expect(Math.abs((got[i] as number) - w)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(w)))
    }
  })

  it('has the gradient in y of the cardinal weights, and in the query points of finite differences', () => {
    const q = linspace(-0.4, 8.4, 19)
    const w = sin(mul(arange(19), 0.7))
    const f = (v: Value): Value => sum(mul(interp1d(x, v, { kind: 'cubic', fillValue: 'extrapolate' })(q), w))
    const g = toFlat(grad(f)(tensor(y0)) as Value)
    const weights = makeInterpSpline(x, eye(x.length), 3).evaluate(q)
    const want = toFlat(matmul(swapaxes(weights, 0, 1), reshape(w, [19, 1])))
    for (const [i, v] of want.entries()) expect(Math.abs((g[i] as number) - v)).toBeLessThanOrEqual(1e-10)
    const at = (p: Value): Value => sum(interp1d(x, tensor(y0), { kind: 'cubic', fillValue: 'extrapolate' })(p))
    const p0 = [0.7, 3.3, 5.1]
    const dq = toFlat(grad(at)(tensor(p0)) as Value)
    for (const [i, p] of p0.entries()) {
      const h = 1e-6
      const fd =
        (Array.from(toFlat(at(tensor([p + h]))))[0] as number) - (Array.from(toFlat(at(tensor([p - h]))))[0] as number)
      expect(Math.abs((dq[i] as number) - fd / (2 * h))).toBeLessThan(1e-7)
    }
  })

  it('gives NaN for the columns that hold a value that is not finite, and fits the others as if it were not there', () => {
    const column = (j: number): number[] => (j === 0 ? y0 : y1)
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY]) {
      const mixed = tensor(y0.map((v, i) => [i === 3 ? bad : v, y1[i] as number]))
      for (const kind of ['slinear', 'cubic'] as const) {
        const got = rows(interp1d(x, mixed, { kind })([0.5, 4.4, 7.7]), 2)
        const clean = toFlat(interp1d(x, tensor(column(1)), { kind })([0.5, 4.4, 7.7]))
        for (const [r, row] of got.entries()) {
          expect(row[0]).toBeNaN()
          expect(row[1]).toBe(clean[r])
        }
      }
    }
    // scipy: a vector with a NaN or an infinity gives NaN at every query for the quadratic and cubic kinds.
    expect(
      Array.from(
        toFlat(interp1d(x, tensor([...y0.slice(0, 5), Infinity, ...y0.slice(6)]), { kind: 'cubic' })([0.5, 6])),
      ),
    ).toEqual([Number.NaN, Number.NaN])
  })

  it('refuses data with too few points for the degree, when first used', () => {
    const f = interp1d([0, 1, 2], [1, 2, 3], { kind: 'cubic' })
    expect(() => f([0.5])).toThrow(/cubic interpolation needs more than 3 points/)
    expect(Array.from(toFlat(interp1d([0, 1, 2], [1, 2, 4], { kind: 'quadratic' })([0.5])))).toHaveLength(1)
  })

  it('fits and evaluates data with thousands of knots (the identity of the old weights would take gigabytes)', () => {
    const n = 3000
    const knots = linspace(0, 10, n)
    const data = sin(mul(knots, 1.3))
    const q = linspace(0.5, 9.5, 2000)
    const got = toFlat(interp1d(knots, data, { kind: 'cubic' })(q))
    const want = toFlat(cubicSpline(knots, data).evaluate(q))
    for (const [i, w] of want.entries()) expect(Math.abs((got[i] as number) - w)).toBeLessThan(1e-9)
  })
})

describe('interp1d at a query that is NaN', () => {
  it.each(['nearest', 'previous', 'next'] as const)('%s takes the last value, as scipy does', (kind) => {
    const f = interp1d([0, 1, 2, 3], [10, 20, 30, 40], { kind, boundsError: false })
    expect(Array.from(toFlat(f([Number.NaN, 1.2])))).toEqual([40, kind === 'next' ? 30 : 20])
    expect(Array.from(toFlat(interp1d([0], [10], { kind, boundsError: false })([Number.NaN])))).toEqual([10])
  })
  it('is not outside the range, so it is neither refused nor filled', () => {
    const f = interp1d([0, 1, 2, 3], [10, 20, 30, 40], { kind: 'nearest', fillValue: -1 })
    expect(Array.from(toFlat(f([Number.NaN, 7])))).toEqual([40, -1])
  })
})

describe('interp at a query that is NaN', () => {
  it('is NaN between knots and the data value for a single knot, as numpy.interp is', () => {
    expect(Array.from(toFlat(interp([Number.NaN, 0.5], [0, 1], [10, 20])))).toEqual([Number.NaN, 15])
    expect(Array.from(toFlat(interp([Number.NaN, 3], [1], [5])))).toEqual([5, 5])
  })
})

describe('makeInterpSpline with the collocation matrix in band storage', () => {
  it('has the coefficients of the dense solve, bit for bit, for every degree and several sizes', () => {
    for (const n of [4, 5, 8, 17, 40]) {
      const points = linspace(0, 1, n)
      const xs = Array.from(toFlat(points)).map((v, i) => v + (0.2 / n) * Math.sin(5 * i))
      const ys = tensor(xs.map((v, i) => [Math.cos(3 * v) + 0.1 * i, Math.sin(v) - 0.2 * i]))
      for (const k of [0, 1, 2, 3, 4, 5]) {
        if (n < k + 1) continue
        const t = Array.from(toFlat(notAKnot(xs, k)))
        const dense = bspline(t, new Float64Array(n), k).designMatrix(xs)
        const want = Array.from(toFlat(solve(dense, ys)))
        const got = Array.from(toFlat(makeInterpSpline(xs, ys, k).coefficients))
        expect(got).toEqual(want)
      }
    }
  })
  it('is differentiable in the values', () => {
    const xs = [0, 0.5, 1.2, 2, 2.6, 3.1, 4]
    const q = [0.3, 1.9, 3.5]
    const f = (v: Value): Value => sum(makeInterpSpline(xs, v, 3).evaluate(q))
    const g = toFlat(grad(f)(tensor([1, 2, 0, -1, 3, 2, 1])) as Value)
    const h = 1e-6
    for (const i of [0, 3, 6]) {
      const shift = (s: number): number => {
        const v = [1, 2, 0, -1, 3, 2, 1]
        v[i] = (v[i] as number) + s
        return Array.from(toFlat(f(tensor(v))))[0] as number
      }
      expect(Math.abs((g[i] as number) - (shift(h) - shift(-h)) / (2 * h))).toBeLessThan(1e-7)
    }
  })
  it('refuses values that are not finite and too few points', () => {
    expect(() => makeInterpSpline([0, 1, 2, 3, 4], [1, Number.NaN, 3, 4, 5])).toThrow(/finite/)
    expect(() => makeInterpSpline([0, 1, 2], [1, 2, 3])).toThrow(/at least 4 points/)
  })
})
