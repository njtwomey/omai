// The Gaussian kernel density estimate and the cross-validated bandwidths against their definitions, written out directly. The estimate
// is the weighted mixture of Gaussians with covariance factor^2 times the weighted data covariance (the divisor 1 - sum w^2), its
// density from the inverse and determinant of that covariance, the factors of Scott and Silverman from the effective sample size, the
// reflection of the kernels across a boundary, and the renormalisation by the kernel mass inside the support (integrated by Simpson's
// rule, not through the normal distribution function). The cross-validation criteria are the leave-one-out log likelihood and the
// least-squares criterion written out pair by pair; a selected bandwidth must be a maximum of the criterion in the range searched.
// Beyond that: a zero weight is the point left out, and the estimate follows the scale and the position of the data. The golden tests
// hold the estimate to scipy and the bandwidths to statsmodels.
import { describe, expect, it } from 'vitest'
import { det, inv } from '../numerics/linalg/index.ts'
import { key, uniform } from '../random/index.ts'
import { reshape, tensor, toFlat } from '../tensor/index.ts'
import { bandwidthCriterion, bandwidthCrossValidation, bandwidthSilverman, gaussianKde } from './density.ts'

const at = <T>(xs: readonly T[], i: number): T => xs[i] as T
const sizes = (n: number): number[] => Array.from({ length: n }, (_, i) => i)
const grid = (a: number, b: number, n: number): number[] => sizes(n).map((i) => a + ((b - a) * i) / (n - 1))

/** A stream of uniform numbers from one seed. */
function stream(seed: number): () => number {
  const u = Array.from(toFlat(uniform(key(seed), [20000])))
  let next = 0
  return () => at(u, next++)
}

/** Approximately normal: the sum of four uniforms, centred and scaled to unit variance. */
const normalish = (u: () => number): number => (u() + u() + u() + u() - 2) * Math.sqrt(3)

function relativeClose(got: number, want: number, rel: number, label: string): void {
  if (!Number.isFinite(want) || want === 0) expect(got, label).toBe(want)
  else expect(Math.abs(got - want), `${label}: ${got} against ${want}`).toBeLessThanOrEqual(rel * Math.abs(want))
}

/** The leave-one-out density at a point of the sample (every other point, one Gaussian each). */
function leaveOneOut(x: readonly number[], i: number, h: number): number {
  let s = 0
  for (const [j, v] of x.entries()) if (j !== i) s += Math.exp(-((at(x, i) - v) ** 2) / (2 * h * h))
  return s / ((x.length - 1) * h * Math.sqrt(2 * Math.PI))
}

/** The cross-validation criterion at a bandwidth, to be maximised, by the definitions. */
function criterionRef(x: readonly number[], h: number, method: 'likelihood' | 'least-squares'): number {
  const n = x.length
  if (method === 'likelihood') return sizes(n).reduce((a, i) => a + Math.log(leaveOneOut(x, i, h)), 0)
  // The integral of the square of the estimate: Gaussians of variance 2 h^2 centred at the differences.
  let squares = 0
  for (const a of x) for (const b of x) squares += Math.exp(-((a - b) ** 2) / (4 * h * h))
  const integral = squares / (n * n * 2 * h * Math.sqrt(Math.PI))
  return (2 / n) * sizes(n).reduce((a, i) => a + leaveOneOut(x, i, h), 0) - integral
}

const DRAWS: readonly (readonly [string, number, (u: () => number) => number])[] = [
  ['normal 60', 60, normalish],
  ['bimodal 80', 80, (u) => (u() < 0.5 ? -2 : 2) + 0.5 * normalish(u)],
  ['ties 30', 30, (u) => Math.floor(u() * 8)],
  ['skewed 45', 45, (u) => -Math.log(1 - u())],
  ['tiny 5', 5, normalish],
]

describe('the cross-validation criteria and the bandwidths that maximise them', () => {
  it.each(DRAWS)('%s: the criteria at several bandwidths are the sums over pairs', (_name, n, draw) => {
    const u = stream(500 + n)
    const x = sizes(n).map(() => draw(u))
    for (const method of ['likelihood', 'least-squares'] as const)
      for (const h of [0.1, 0.4, 1, 3])
        relativeClose(bandwidthCriterion(x, h, { method }), criterionRef(x, h, method), 1e-10, `${method} ${h}`)
  })

  it('the documented criterion: two points a unit apart at bandwidth 1 have the leave-one-out log likelihood 2 log N(1)', () => {
    expect(bandwidthCriterion([0, 1], 1)).toBeCloseTo(2 * Math.log(Math.exp(-0.5) / Math.sqrt(2 * Math.PI)), 12)
  })

  it.each(DRAWS)(
    '%s: the selected bandwidths are maxima of the criteria within the range searched',
    (_name, n, draw) => {
      const u = stream(500 + n)
      const x = sizes(n).map(() => draw(u))
      const centre = Math.log(bandwidthSilverman(x))
      for (const method of ['likelihood', 'least-squares'] as const) {
        const h = bandwidthCrossValidation(x, { method })
        const best = criterionRef(x, h, method)
        // The range is a factor of ten either way of Silverman's bandwidth.
        expect(Math.log(h)).toBeGreaterThanOrEqual(centre - Math.LN10 - 1e-9)
        expect(Math.log(h)).toBeLessThanOrEqual(centre + Math.LN10 + 1e-9)
        for (const s of grid(centre - Math.LN10, centre + Math.LN10, 241))
          expect(best, `${method} at ${Math.exp(s)}`).toBeGreaterThanOrEqual(
            criterionRef(x, Math.exp(s), method) - 1e-9 * Math.max(1, Math.abs(best)),
          )
        // An interior maximum is a stationary point of the criterion in the log of the bandwidth.
        const edge = Math.abs(Math.abs(Math.log(h) - centre) - Math.LN10) < 1e-6
        if (!edge) {
          const step = 1e-5
          const slope =
            (criterionRef(x, h * Math.exp(step), method) - criterionRef(x, h * Math.exp(-step), method)) / (2 * step)
          expect(Math.abs(slope), `${method} slope`).toBeLessThan(1e-4 * Math.max(1, Math.abs(best)))
        }
      }
    },
  )
})

interface KdeSpec {
  readonly weights?: readonly number[]
  readonly bandwidth?: 'scott' | 'silverman' | number
  readonly boundary?: {
    readonly lower?: number
    readonly upper?: number
    readonly method?: 'reflection' | 'renormalisation'
  }
}

/** The mass of a Gaussian kernel centred at c with standard deviation h on [lo, hi], by Simpson's rule on 2000 panels. */
function kernelMass(c: number, h: number, lo: number, hi: number): number {
  const a = Math.max(lo, c - 14 * h)
  const b = Math.min(hi, c + 14 * h)
  const panels = 2000
  const step = (b - a) / panels
  const pdf = (t: number): number => Math.exp(-((t - c) ** 2) / (2 * h * h)) / (h * Math.sqrt(2 * Math.PI))
  let s = pdf(a) + pdf(b)
  for (let i = 1; i < panels; i++) s += pdf(a + i * step) * (i % 2 === 0 ? 2 : 4)
  return (s * step) / 3
}

/** The Gaussian kernel density estimate by its definition. */
function kdeRef(rows: readonly (readonly number[])[], spec: KdeSpec = {}) {
  const n = rows.length
  const d = at(rows, 0).length
  const total = (spec.weights ?? sizes(n).map(() => 1)).reduce((a, v) => a + v, 0)
  const w = (spec.weights ?? sizes(n).map(() => 1)).map((v) => v / total)
  const w2 = w.reduce((a, v) => a + v * v, 0)
  const neff = 1 / w2
  const mean = sizes(d).map((c) => rows.reduce((a, r, i) => a + at(w, i) * at(r, c), 0))
  const covariance = sizes(d).flatMap((a) =>
    sizes(d).map(
      (b) => rows.reduce((s, r, i) => s + at(w, i) * (at(r, a) - at(mean, a)) * (at(r, b) - at(mean, b)), 0) / (1 - w2),
    ),
  )
  const rule = spec.bandwidth ?? 'scott'
  const factor =
    typeof rule === 'number'
      ? rule
      : rule === 'scott'
        ? neff ** (-1 / (d + 4))
        : ((neff * (d + 2)) / 4) ** (-1 / (d + 4))
  const K = covariance.map((v) => v * factor * factor)
  const matrix = reshape(tensor(K), [d, d])
  const precision = Array.from(toFlat(inv(matrix)))
  const determinant = Number(toFlat(det(matrix))[0])
  const norm = Math.sqrt((2 * Math.PI) ** d * determinant)
  const raw = (z: readonly number[]): number =>
    rows.reduce((total, r, i) => {
      const diff = z.map((v, c) => v - at(r, c))
      const quad = diff.reduce(
        (a, dv, p) => a + dv * diff.reduce((b, dq, q) => b + at(precision, p * d + q) * dq, 0),
        0,
      )
      return total + (at(w, i) * Math.exp(-0.5 * quad)) / norm
    }, 0)
  const h = Math.sqrt(at(K, 0))
  const density = (z: readonly number[]): number => {
    const b = spec.boundary
    if (b === undefined) return raw(z)
    const lo = b.lower ?? Number.NEGATIVE_INFINITY
    const hi = b.upper ?? Number.POSITIVE_INFINITY
    const x = at(z, 0)
    if (x < lo || x > hi) return 0
    if ((b.method ?? 'reflection') === 'reflection')
      return raw([x]) + (Number.isFinite(lo) ? raw([2 * lo - x]) : 0) + (Number.isFinite(hi) ? raw([2 * hi - x]) : 0)
    return raw([x]) / kernelMass(x, h, lo, hi)
  }
  return { factor, neff, K, density }
}

describe('gaussianKde is the weighted mixture of Gaussians', () => {
  interface Case {
    readonly name: string
    readonly n: number
    readonly d: number
    readonly draw: (u: () => number) => number[]
    readonly options: Record<string, unknown>
    readonly points?: readonly number[]
  }
  const cases: readonly Case[] = [
    { name: '1d scott', n: 50, d: 1, draw: (u) => [normalish(u)], options: {} },
    {
      name: '1d silverman weights',
      n: 40,
      d: 1,
      draw: (u) => [normalish(u)],
      options: { bandwidth: 'silverman', weights: 'random' },
    },
    { name: '1d weights with a zero', n: 20, d: 1, draw: (u) => [normalish(u)], options: { weights: 'zero' } },
    { name: '1d factor', n: 30, d: 1, draw: (u) => [normalish(u)], options: { bandwidth: 0.2 } },
    {
      name: '1d reflection',
      n: 50,
      d: 1,
      draw: (u) => [-Math.log(1 - u())],
      options: { boundary: { lower: 0 } },
      points: grid(-0.5, 6, 15),
    },
    {
      name: '1d reflection both',
      n: 50,
      d: 1,
      draw: (u) => [u()],
      options: { boundary: { lower: 0, upper: 1 } },
      points: grid(-0.4, 1.4, 15),
    },
    {
      name: '1d renormalisation',
      n: 50,
      d: 1,
      draw: (u) => [u()],
      options: { boundary: { lower: 0, upper: 1, method: 'renormalisation' } },
      points: grid(-0.4, 1.4, 15),
    },
    {
      name: '1d renormalisation, one side',
      n: 50,
      d: 1,
      draw: (u) => [-Math.log(1 - u())],
      options: { boundary: { upper: 3, method: 'renormalisation' } },
      points: grid(-1, 4, 15),
    },
    { name: '2d scott', n: 40, d: 2, draw: (u) => [normalish(u), normalish(u) + 0.5], options: {} },
    {
      name: '3d weights',
      n: 30,
      d: 3,
      draw: (u) => [normalish(u), normalish(u), normalish(u)],
      options: { weights: 'random' },
    },
    {
      name: '4d silverman',
      n: 25,
      d: 4,
      draw: (u) => [normalish(u), normalish(u) * 2, normalish(u), u()],
      options: { bandwidth: 'silverman' },
    },
    { name: 'two points', n: 2, d: 1, draw: (u) => [u()], options: {} },
  ]

  it.each(cases)('$name: the factor, the covariance, the density and its logarithm', (c) => {
    const u = stream(900 + c.n + c.d)
    const rows = sizes(c.n).map(() => c.draw(u))
    const options: Record<string, unknown> = { ...c.options }
    if (c.options['weights'] === 'random') options['weights'] = sizes(c.n).map(() => 0.1 + u())
    if (c.options['weights'] === 'zero') options['weights'] = sizes(c.n).map((i) => (i === 3 ? 0 : 0.1 + u()))
    const kde = gaussianKde(c.d === 1 ? rows.map((r) => at(r, 0)) : rows, options)
    const ref = kdeRef(rows, options as KdeSpec)
    relativeClose(kde.factor, ref.factor, 1e-12, 'factor')
    relativeClose(kde.neff, ref.neff, 1e-12, 'effective size')
    for (const [i, v] of Array.from(toFlat(kde.covariance)).entries())
      relativeClose(v, at(ref.K, i), 1e-10, `covariance ${i}`)
    const points =
      c.points?.map((x) => [x]) ??
      sizes(12)
        .map(() => sizes(c.d).map(() => (u() - 0.5) * 8))
        .concat([sizes(c.d).map(() => 60), sizes(c.d).map(() => 0), sizes(c.d).map(() => -0.3)])
    const query = c.d === 1 ? points.map((p) => at(p, 0)) : points
    const density = Array.from(toFlat(kde.evaluate(query)))
    const logpdf = Array.from(toFlat(kde.logpdf(query)))
    for (const [i, p] of points.entries()) {
      const want = ref.density(p)
      // Far in the tails the estimate underflows to 0 (and its logarithm to minus infinity); elsewhere it is the mixture.
      if (want < 1e-290) expect(at(density, i), `point ${i}`).toBeLessThan(1e-280)
      else {
        relativeClose(at(density, i), want, 1e-9, `density at point ${i}`)
        relativeClose(at(logpdf, i), Math.log(want), 1e-9, `log density at point ${i}`)
      }
    }
  })

  it('a zero weight is the point left out', () => {
    const u = stream(77)
    const x = sizes(21).map(() => normalish(u))
    const weights = sizes(21).map((i) => (i === 5 ? 0 : 0.2 + u()))
    const kept = sizes(21).filter((i) => i !== 5)
    const weighted = gaussianKde(x, { weights })
    const dropped = gaussianKde(
      kept.map((i) => at(x, i)),
      { weights: kept.map((i) => at(weights, i)) },
    )
    relativeClose(weighted.factor, dropped.factor, 1e-12, 'factor')
    const points = grid(-3, 3, 13)
    for (const [i, v] of Array.from(toFlat(weighted.evaluate(points))).entries())
      relativeClose(v, at(Array.from(toFlat(dropped.evaluate(points))), i), 1e-12, `point ${i}`)
  })

  it('the estimate follows the scale and the position of the data (Scott and Silverman are scale free)', () => {
    const u = stream(78)
    const x = sizes(40).map(() => normalish(u))
    const a = 3.5
    const b = -7
    const points = grid(-3, 3, 13)
    for (const bandwidth of ['scott', 'silverman'] as const) {
      const base = Array.from(toFlat(gaussianKde(x, { bandwidth }).evaluate(points)))
      const moved = Array.from(
        toFlat(
          gaussianKde(
            x.map((v) => a * v + b),
            { bandwidth },
          ).evaluate(points.map((p) => a * p + b)),
        ),
      )
      for (const [i, v] of moved.entries()) relativeClose(v * a, at(base, i), 1e-10, `${bandwidth} point ${i}`)
    }
  })

  it('integrates to 1 over the line (Simpson on a fine grid)', () => {
    const u = stream(79)
    const x = sizes(30).map(() => normalish(u))
    const points = grid(-12, 12, 4801)
    const f = Array.from(toFlat(gaussianKde(x).evaluate(points)))
    const step = 24 / 4800
    let s = at(f, 0) + at(f, 4800)
    for (let i = 1; i < 4800; i++) s += at(f, i) * (i % 2 === 0 ? 2 : 4)
    expect((s * step) / 3).toBeCloseTo(1, 8)
  })
})
