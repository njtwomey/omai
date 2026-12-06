// Interpolation against the definition. interp is piecewise-linear interpolation written as a scan for the interval of each query, with
// the period handled by laying the data out on the line again and again; interp1d is the same line, the step kinds by their rule
// (nearest, previous, next), and the spline kinds by what a spline of that degree must do (pass through the data, and reproduce a
// polynomial of its degree, extrapolation included); a B-spline is evaluated by the de Boor recurrence, a different route from the
// basis sums, its derivative from the coefficients of the derivative spline, its integral by Gauss quadrature of the pieces; and
// the grid interpolator is the product of the weights of the axes, with the multilinear functions reproduced exactly. Gradients are
// held to linearity (the gradient in the data is the interpolation of unit vectors) and to differences of the reference in the
// queries (the interpolants are piecewise linear, so differences straddling no knot are exact). Golden tests hold the same functions
// to scipy and numpy.
import { describe, expect, it } from 'vitest'
import { grad, jvp } from '../../autodiff/index.ts'
import { mul, reshape, stack, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { bspline, interp, interp1d, makeInterpSpline, notAKnot, regularGridInterpolator } from './index.ts'

const sizes = (n: number): number[] => Array.from({ length: n }, (_, i) => i)
const grid = (a: number, b: number, n: number): number[] => sizes(n).map((i) => a + ((b - a) * i) / (n - 1))
const at = <T>(xs: readonly T[], i: number): T => xs[i] as T

// Nine uneven knots on about [-1, 3], data of both signs, and queries between, on and beyond the knots.
const KNOTS = grid(-1, 3, 9).map((v, i) => v + 0.15 * Math.sin(1.7 * i))
const DATA = sizes(9).map((i) => 3 * Math.cos(2.3 * i))
const GENERIC = grid(-1.6, 3.7, 23)
const QUERIES = [...GENERIC, at(KNOTS, 0), at(KNOTS, 3), at(KNOTS, 8)]
const WEIGHTS = sizes(26).map((i) => Math.cos(0.9 * i))
const INSIDE = grid(-0.93, 2.93, 17)

function expectClose(got: Value | readonly number[], want: readonly number[], tol: number, label: string): void {
  const flat = Array.isArray(got) ? (got as number[]) : toFlat(got as Value)
  expect(flat.length, label).toBe(want.length)
  for (const [i, w] of want.entries()) {
    const g = at(Array.from(flat), i)
    if (Number.isNaN(w)) expect(g, `${label} [${i}]`).toBeNaN()
    else
      expect(Math.abs(g - w), `${label} [${i}]: ${g} against ${w}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(w)))
  }
}

/** The line through the segment of the data that holds q (the first with q at or below its right end), extended past the ends. */
function line(xs: readonly number[], fs: readonly number[], q: number): number {
  let i = 0
  while (i < xs.length - 2 && q > at(xs, i + 1)) i++
  return at(fs, i) + ((q - at(xs, i)) * (at(fs, i + 1) - at(fs, i))) / (at(xs, i + 1) - at(xs, i))
}

interface Ends {
  readonly left?: number
  readonly right?: number
  readonly period?: number
}

/**
 * numpy.interp by definition. With a period the data are laid out again and again along the line, and the query read there. With
 * (homogeneous) the constants beyond the ends are 0, which is the part of the value that depends on the data: the gradient in the data.
 */
function interpRef(
  q: number,
  xs: readonly number[],
  fs: readonly number[],
  ends: Ends = {},
  homogeneous = false,
): number {
  if (Number.isNaN(q)) return Number.NaN
  if (ends.period !== undefined) {
    const points = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
      .flatMap((j) => xs.map((x, i) => ({ x: x + j * (ends.period as number), f: at(fs, i) })))
      .sort((a, b) => a.x - b.x)
    return line(
      points.map((p) => p.x),
      points.map((p) => p.f),
      q,
    )
  }
  if (q < at(xs, 0)) return ends.left === undefined ? at(fs, 0) : homogeneous ? 0 : ends.left
  if (q > at(xs, xs.length - 1)) return ends.right === undefined ? at(fs, fs.length - 1) : homogeneous ? 0 : ends.right
  return line(xs, fs, q)
}

const unit = (i: number, n: number): number[] => sizes(n).map((j) => (i === j ? 1 : 0))

/** The slope of a function of one variable at q by a central difference (exact for a piecewise linear function away from its knots). */
const slope = (f: (q: number) => number, q: number): number => (f(q + 1e-7) - f(q - 1e-7)) / 2e-7

describe('interp is numpy.interp by definition', () => {
  const withNaN = [...QUERIES, Number.NaN]
  const cases: readonly (readonly [string, Ends])[] = [
    ['default ends', {}],
    ['left and right given', { left: -2, right: 5 }],
    ['periodic', { period: 4.5 }],
  ]

  it.each(cases)('values: %s, at queries between, on and beyond the knots, and a NaN', (_name, ends) => {
    expectClose(
      interp(withNaN, KNOTS, DATA, ends),
      withNaN.map((q) => interpRef(q, KNOTS, DATA, ends)),
      1e-12,
      'interp',
    )
  })

  it('a periodic interpolant repeats with the period, and a flat one is flat', () => {
    const shifted = GENERIC.map((q) => q + 3 * 4.5)
    expectClose(
      interp(shifted, KNOTS, DATA, { period: 4.5 }),
      toFlat(interp(GENERIC, KNOTS, DATA, { period: 4.5 })) as number[],
      1e-12,
      'period',
    )
    for (const v of toFlat(
      interp(
        QUERIES,
        KNOTS,
        DATA.map(() => 0),
      ),
    ))
      expect(v + 0).toBe(0)
    for (const v of toFlat(
      interp(
        QUERIES,
        KNOTS,
        DATA.map(() => 0),
        { period: 4.5 },
      ),
    ))
      expect(v + 0).toBe(0)
  })

  it.each(cases)('gradients in the queries and in the data: %s', (_name, ends) => {
    const w = tensor(WEIGHTS.slice(0, 23))
    const dq = grad((q: Value) => sum(mul(interp(q, KNOTS, DATA, ends), w)))(tensor(GENERIC)) as Value
    expectClose(
      dq,
      GENERIC.map((q, r) => at(WEIGHTS, r) * slope((x) => interpRef(x, KNOTS, DATA, ends), q)),
      1e-6,
      'in the queries',
    )
    const df = grad((f: Value) => sum(mul(interp(GENERIC, KNOTS, f, ends), w)))(tensor(DATA)) as Value
    // Linear in the data: the gradient in the data is the interpolation of each unit vector, summed with the weights.
    expectClose(
      df,
      sizes(9).map((i) =>
        GENERIC.reduce((a, q, r) => a + at(WEIGHTS, r) * interpRef(q, KNOTS, unit(i, 9), ends, true), 0),
      ),
      1e-12,
      'in the data',
    )
  })

  it('the tangent along a direction in the queries and the data', () => {
    const dq = WEIGHTS.slice(0, 23)
    const df = sizes(9).map((i) => Math.cos(i))
    const tangent = jvp(
      ([q, f]: Value[]) => interp(q as Value, KNOTS, f as Value),
      [tensor(GENERIC), tensor(DATA)],
      [tensor(dq), tensor(df)],
    ).tangent as Value
    expectClose(
      tangent,
      GENERIC.map((q, r) => at(dq, r) * slope((x) => interpRef(x, KNOTS, DATA), q) + interpRef(q, KNOTS, df, {}, true)),
      1e-6,
      'tangent',
    )
  })
})

describe('interp1d', () => {
  const WIDE = [DATA, sizes(9).map((i) => Math.sin(0.4 * i))]
  const columns = (c: number): number[] => WIDE[c] as number[]
  const wide = stack([tensor(columns(0)), tensor(columns(1))], 1)
  const withNaN = [...QUERIES, Number.NaN]

  it('linear: the line of each segment, extended past the ends; a NaN query is NaN', () => {
    const lin = interp1d(KNOTS, DATA, { fillValue: 'extrapolate' })
    expectClose(
      lin(withNaN),
      withNaN.map((q) => (Number.isNaN(q) ? Number.NaN : line(KNOTS, DATA, q))),
      1e-12,
      'linear',
    )
    const both = toFlat(interp1d(KNOTS, wide, { fillValue: 'extrapolate' })(withNaN))
    for (const c of [0, 1])
      expectClose(
        withNaN.map((_, r) => at(Array.from(both), r * 2 + c)),
        withNaN.map((q) => (Number.isNaN(q) ? Number.NaN : line(KNOTS, columns(c), q))),
        1e-12,
        `column ${c}`,
      )
  })

  it('linear: the gradients in the queries and in the data (one column and two)', () => {
    const w = tensor(WEIGHTS.slice(0, 23))
    const lin = (y: Value) => interp1d(KNOTS, y, { fillValue: 'extrapolate' })
    expectClose(
      grad((q: Value) => sum(mul(lin(tensor(DATA))(q), w)))(tensor(GENERIC)) as Value,
      GENERIC.map((q, r) => at(WEIGHTS, r) * slope((x) => line(KNOTS, DATA, x), q)),
      1e-6,
      'in the queries',
    )
    expectClose(
      grad((y: Value) => sum(mul(lin(y)(GENERIC), w)))(tensor(DATA)) as Value,
      sizes(9).map((i) => GENERIC.reduce((a, q, r) => a + at(WEIGHTS, r) * line(KNOTS, unit(i, 9), q), 0)),
      1e-12,
      'in one column',
    )
    const w2 = reshape(tensor(WEIGHTS.slice(0, 23).flatMap((v) => [v, 2 * v])), [23, 2])
    const g = toFlat(grad((y: Value) => sum(mul(lin(y)(GENERIC), w2)))(wide) as Value)
    for (const c of [0, 1])
      for (const i of sizes(9))
        expect(
          Math.abs(
            at(Array.from(g), i * 2 + c) -
              (c + 1) * GENERIC.reduce((a, q, r) => a + at(WEIGHTS, r) * line(KNOTS, unit(i, 9), q), 0),
          ),
          `entry ${i},${c}`,
        ).toBeLessThan(1e-12)
  })

  /** The step kinds by their rule, with a NaN outside the range and the last value for a NaN query. */
  function stepRef(kind: 'nearest' | 'previous' | 'next', q: number, fs: readonly number[]): number {
    if (Number.isNaN(q)) return at(fs, fs.length - 1)
    if (q < at(KNOTS, 0) || q > at(KNOTS, 8)) return Number.NaN
    if (kind === 'previous') return at(fs, KNOTS.filter((x) => x <= q).length - 1)
    if (kind === 'next')
      return at(
        fs,
        KNOTS.findIndex((x) => x >= q),
      )
    const lower = KNOTS.filter((x) => x <= q).length - 1
    const upper = KNOTS.findIndex((x) => x >= q)
    // The nearer of the two knots around q, the lower one when halfway.
    return q - at(KNOTS, lower) <= at(KNOTS, upper) - q ? at(fs, lower) : at(fs, upper)
  }

  it.each(['nearest', 'previous', 'next'] as const)('%s takes the data of the knot its rule names', (kind) => {
    const f = interp1d(KNOTS, DATA, { kind, boundsError: false })
    expectClose(
      f(withNaN),
      withNaN.map((q) => stepRef(kind, q, DATA)),
      0,
      kind,
    )
    // Halfway between two knots, nearest takes the lower one.
    if (kind === 'nearest')
      expectClose(interp1d([0, 1, 2, 3], [10, 20, 30, 40], { kind })([0.5, 1.5, 2.5]), [10, 20, 30], 0, 'halfway')
    const w = tensor(WEIGHTS.slice(0, INSIDE.length))
    expectClose(
      grad((y: Value) => sum(mul(interp1d(KNOTS, y, { kind, boundsError: false })(INSIDE), w)))(tensor(DATA)) as Value,
      sizes(9).map((i) => INSIDE.reduce((a, q, r) => a + at(WEIGHTS, r) * stepRef(kind, q, unit(i, 9)), 0)),
      1e-12,
      `gradient ${kind}`,
    )
  })

  it('zero order holds the data of the knot before, as previous does', () => {
    const zero = toFlat(interp1d(KNOTS, DATA, { kind: 'zero', fillValue: 'extrapolate' })(INSIDE))
    expectClose(
      zero,
      INSIDE.map((q) => stepRef('previous', q, DATA)),
      1e-12,
      'zero',
    )
  })

  const cases = [
    ['slinear', 1],
    ['quadratic', 2],
    ['cubic', 3],
  ] as const

  it.each(cases)(
    '%s passes through the data and reproduces every polynomial of its degree, beyond the data too',
    (kind, degree) => {
      const f = interp1d(KNOTS, DATA, { kind, fillValue: 'extrapolate' })
      expectClose(f(KNOTS), DATA, 1e-9, `${kind} through the data`)
      const poly = (x: number): number =>
        sizes(degree + 1).reduce((a, p) => a + (p % 2 === 0 ? 1 : -0.7) * (p + 1) * x ** p, 0)
      const g = interp1d(KNOTS, KNOTS.map(poly), { kind, fillValue: 'extrapolate' })
      expectClose(g(QUERIES), QUERIES.map(poly), 1e-8, `${kind} polynomial`)
    },
  )
})

/** The de Boor recurrence: the value at x of the spline with knots t, coefficients c and degree k, the end pieces extended past the base interval. */
function deBoor(t: readonly number[], c: readonly number[], k: number, x: number, extrapolate = true): number {
  const n = t.length - k - 1
  if (Number.isNaN(x) || (!extrapolate && (x < at(t, k) || x > at(t, n)))) return Number.NaN
  let l = k
  while (l < n - 1 && at(t, l + 1) <= x) l++
  const d = sizes(k + 1).map((j) => at(c, j + l - k))
  for (let r = 1; r <= k; r++)
    for (let j = k; j >= r; j--) {
      const alpha = (x - at(t, j + l - k)) / (at(t, j + 1 + l - r) - at(t, j + l - k))
      d[j] = (1 - alpha) * at(d, j - 1) + alpha * at(d, j)
    }
  return at(d, k)
}

/** The coefficients and knots of the derivative of a spline, a spline of one degree less. */
function derivativeOf(t: readonly number[], c: readonly number[], k: number): { t: number[]; c: number[]; k: number } {
  if (k === 0) return { t: t.slice(1, -1), c: c.slice(1).map(() => 0), k: 0 }
  return {
    t: t.slice(1, -1),
    c: sizes(c.length - 1).map((i) => (k * (at(c, i + 1) - at(c, i))) / (at(t, i + k + 1) - at(t, i + 1))),
    k: k - 1,
  }
}

/** The integral of a spline over [a, b] by three-point Gauss-Legendre on each piece (exact to degree 5). */
function integralOf(t: readonly number[], c: readonly number[], k: number, a: number, b: number): number {
  const cuts = [a, ...[...new Set(t)].filter((v) => v > a && v < b).sort((x, y) => x - y), b]
  const nodes = [-Math.sqrt(0.6), 0, Math.sqrt(0.6)]
  const gaussWeights = [5 / 9, 8 / 9, 5 / 9]
  let total = 0
  for (let i = 0; i + 1 < cuts.length; i++) {
    const lo = at(cuts, i)
    const hi = at(cuts, i + 1)
    for (const [j, u] of nodes.entries())
      total += (at(gaussWeights, j) * (hi - lo) * deBoor(t, c, k, (lo + hi) / 2 + ((hi - lo) / 2) * u)) / 2
  }
  return total
}

describe('B-splines are the de Boor recurrence', () => {
  const withNaN = [...QUERIES, Number.NaN]
  const CLAMPED = [...[-1, -1, -1], ...grid(-1, 3, 7), ...[3, 3, 3]]
  const COEFFICIENTS = sizes(9).map((i) => Math.cos(1.3 * i))

  it.each([0, 1, 2, 3, 4, 5])('degree %i on not-a-knot knots: values, with the end pieces extended', (k) => {
    const t = toFlat(notAKnot(KNOTS, k))
    // A NaN is NaN for every degree above 0; a step spline has no interval to find for it.
    const queries = k === 0 ? QUERIES : withNaN
    expectClose(
      bspline(t, DATA, k).evaluate(queries),
      queries.map((q) => deBoor(Array.from(t), DATA, k, q)),
      1e-10,
      `degree ${k}`,
    )
  })

  it('clamped knots: values without extrapolation (NaN beyond the base interval), and two columns of coefficients', () => {
    expectClose(
      bspline(CLAMPED, COEFFICIENTS, 3, false).evaluate(withNaN),
      withNaN.map((q) => deBoor(CLAMPED, COEFFICIENTS, 3, q, false)),
      1e-12,
      'no extrapolation',
    )
    const second = DATA
    const both = toFlat(bspline(CLAMPED, stack([tensor(COEFFICIENTS), tensor(second)], 1), 3).evaluate(QUERIES))
    for (const [c, coefficients] of [COEFFICIENTS, second].entries())
      expectClose(
        QUERIES.map((_, r) => at(Array.from(both), r * 2 + c)),
        QUERIES.map((q) => deBoor(CLAMPED, coefficients, 3, q)),
        1e-12,
        `column ${c}`,
      )
  })

  it('derivatives are the splines of the differenced coefficients, and the integral is the Gauss quadrature of the pieces', () => {
    const s = bspline(CLAMPED, COEFFICIENTS, 3)
    const d1 = derivativeOf(CLAMPED, COEFFICIENTS, 3)
    const d2 = derivativeOf(d1.t, d1.c, d1.k)
    const inside = INSIDE
    expectClose(
      s.evaluate(inside, 1),
      inside.map((q) => deBoor(d1.t, d1.c, d1.k, q)),
      1e-10,
      'first derivative',
    )
    expectClose(
      s.evaluate(inside, 2),
      inside.map((q) => deBoor(d2.t, d2.c, d2.k, q)),
      1e-9,
      'second derivative',
    )
    expect(Number(toFlat(s.integrate(-0.5, 2.5))[0])).toBeCloseTo(integralOf(CLAMPED, COEFFICIENTS, 3, -0.5, 2.5), 10)
    // The antiderivative changes by the integral between two points.
    const anti = toFlat(s.evaluate(inside, -1))
    for (let r = 1; r < inside.length; r++)
      expect(at(Array.from(anti), r) - at(Array.from(anti), 0)).toBeCloseTo(
        integralOf(CLAMPED, COEFFICIENTS, 3, at(inside, 0), at(inside, r)),
        9,
      )
  })

  it('the basis functions at a point of the base interval are non-negative and sum to one', () => {
    for (const k of [0, 1, 2, 3, 4, 5]) {
      const t = toFlat(notAKnot(KNOTS, k))
      const lo = at(Array.from(t), k)
      const hi = at(Array.from(t), t.length - k - 1)
      const inside = [...grid(lo, hi, 31), at(KNOTS, 4)]
      const basis = bspline(t, DATA, k).designMatrix(inside)
      const flat = Array.from(toFlat(basis))
      const n = flat.length / inside.length
      for (const r of sizes(inside.length)) {
        const row = flat.slice(r * n, (r + 1) * n)
        expect(
          row.reduce((a, v) => a + v, 0),
          `degree ${k} row ${r}`,
        ).toBeCloseTo(1, 12)
        for (const v of row) expect(v).toBeGreaterThanOrEqual(-1e-14)
      }
    }
  })
})

describe('makeInterpSpline', () => {
  it.each([1, 2, 3, 5])(
    'degree %i passes through the data and reproduces a polynomial of its degree and its derivative',
    (k) => {
      const s = makeInterpSpline(KNOTS, DATA, k)
      expectClose(s.evaluate(KNOTS), DATA, 1e-9, 'through the data')
      const poly = (x: number): number =>
        sizes(k + 1).reduce((a, p) => a + (p % 2 === 0 ? 0.5 : -0.3) * (p + 1) * x ** p, 0)
      const dpoly = (x: number): number =>
        sizes(k + 1).reduce((a, p) => a + (p === 0 ? 0 : (p % 2 === 0 ? 0.5 : -0.3) * (p + 1) * p * x ** (p - 1)), 0)
      const f = makeInterpSpline(KNOTS, KNOTS.map(poly), k)
      expectClose(f.evaluate(QUERIES), QUERIES.map(poly), 1e-7, 'polynomial')
      expectClose(f.evaluate(INSIDE, 1), INSIDE.map(dpoly), 1e-6, 'derivative')
    },
  )

  it('degree 1 is piecewise-linear interpolation', () => {
    expectClose(
      makeInterpSpline(KNOTS, DATA, 1).evaluate(INSIDE),
      INSIDE.map((q) => line(KNOTS, DATA, q)),
      1e-12,
      'degree 1',
    )
  })
})

describe('regularGridInterpolator', () => {
  const AXIS_Y = grid(0, 2, 5)
  const VALUES = sizes(9).map((i) => sizes(5).map((j) => 2 * Math.cos(0.77 * (i * 5 + j))))
  const POINTS = grid(-1.4, 3.4, 12).map((x, i) => [x, -0.3 + (2.5 * i) / 11])
  const INNER = grid(-0.6, 2.6, 7).map((x, i) => [x, 0.17 + (1.7 * i) / 6])

  /** Multilinear interpolation by definition: the corners of the cell, weighted by the fractions along each axis (extended past the ends). */
  function bilinear(values: readonly (readonly number[])[], p: readonly number[]): number {
    const cell = (xs: readonly number[], v: number): [number, number] => {
      let i = 0
      while (i < xs.length - 2 && v > at(xs, i + 1)) i++
      return [i, (v - at(xs, i)) / (at(xs, i + 1) - at(xs, i))]
    }
    const [i, s] = cell(KNOTS, at(p, 0))
    const [j, t] = cell(AXIS_Y, at(p, 1))
    const v = (a: number, b: number): number => at(at(values, a), b)
    return (1 - s) * (1 - t) * v(i, j) + s * (1 - t) * v(i + 1, j) + (1 - s) * t * v(i, j + 1) + s * t * v(i + 1, j + 1)
  }

  const nearestIndex = (xs: readonly number[], v: number): number =>
    sizes(xs.length).reduce((best, i) => (Math.abs(at(xs, i) - v) < Math.abs(at(xs, best) - v) ? i : best), 0)

  const inside = (p: readonly number[]): boolean =>
    at(p, 0) >= at(KNOTS, 0) && at(p, 0) <= at(KNOTS, 8) && at(p, 1) >= 0 && at(p, 1) <= 2

  it('multilinear, with NaN beyond the grid by default and extended past it with a null fill', () => {
    const f = regularGridInterpolator([KNOTS, AXIS_Y], VALUES, { boundsError: false })
    expectClose(
      f(POINTS),
      POINTS.map((p) => (inside(p) ? bilinear(VALUES, p) : Number.NaN)),
      1e-12,
      'filled',
    )
    const extended = regularGridInterpolator([KNOTS, AXIS_Y], VALUES, { boundsError: false, fillValue: null })
    expectClose(
      extended(POINTS),
      POINTS.map((p) => bilinear(VALUES, p)),
      1e-12,
      'extended',
    )
    expectClose(
      f(POINTS.slice(0, 3)),
      POINTS.slice(0, 3).map((p) => (inside(p) ? bilinear(VALUES, p) : Number.NaN)),
      1e-12,
      'a few points',
    )
  })

  it('nearest takes the value at the nearest node of each axis', () => {
    const f = regularGridInterpolator([KNOTS, AXIS_Y], VALUES, {
      method: 'nearest',
      boundsError: false,
      fillValue: null,
    })
    expectClose(
      f(POINTS),
      POINTS.map((p) => at(at(VALUES, nearestIndex(KNOTS, at(p, 0))), nearestIndex(AXIS_Y, at(p, 1)))),
      0,
      'nearest',
    )
  })

  it('a function that is linear in each variable, a + b x + c y + d x y, is reproduced exactly, past the grid too', () => {
    const affine = (p: readonly number[]): number => 1.5 - 0.7 * at(p, 0) + 2.2 * at(p, 1) + 0.9 * at(p, 0) * at(p, 1)
    const values = KNOTS.map((x) => AXIS_Y.map((y) => affine([x, y])))
    const f = regularGridInterpolator([KNOTS, AXIS_Y], values, { boundsError: false, fillValue: null })
    expectClose(f(POINTS), POINTS.map(affine), 1e-12, 'affine')
  })

  it('the gradient in the grid values is the interpolation of each unit grid, and in the points the difference of the reference', () => {
    const f = (v: Value) => regularGridInterpolator([KNOTS, AXIS_Y], v)
    const flatGrad = toFlat(grad((v: Value) => sum(f(v)(tensor(INNER))))(tensor(VALUES)) as Value)
    for (const i of sizes(9))
      for (const j of sizes(5)) {
        const unitGrid = sizes(9).map((a) => sizes(5).map((b) => (a === i && b === j ? 1 : 0)))
        const want = INNER.reduce((total, p) => total + bilinear(unitGrid, p), 0)
        expect(Math.abs(at(Array.from(flatGrad), i * 5 + j) - want), `value ${i},${j}`).toBeLessThan(1e-12)
      }
    const dp = toFlat(grad((p: Value) => sum(f(tensor(VALUES))(p)))(tensor(INNER)) as Value)
    for (const [r, p] of INNER.entries())
      for (const axis of [0, 1]) {
        const shifted = (h: number): number =>
          bilinear(
            VALUES,
            p.map((v, a) => (a === axis ? v + h : v)),
          )
        expect(
          Math.abs(at(Array.from(dp), r * 2 + axis) - (shifted(1e-7) - shifted(-1e-7)) / 2e-7),
          `point ${r} axis ${axis}`,
        ).toBeLessThan(1e-6)
      }
  })
})
