// The Reinsch route of the cubic smoothing spline (DS-2 of the efficiency review): one penalty costs O(n) where the dense route solved
// an n x n system. The reference is the dense route itself, kept here as the oracle (K = Q R^-1 Q^T, S = (W + lam K)^-1 W, the
// golden-section search on the GCV score), at sizes where it is cheap; scipy's `make_smoothing_spline` is the reference of
// `univariate.test.ts` (fixtures `numerics/interpolate/univariate`).
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { maxOf, OmaiError } from '../../base/index.ts'
import {
  add,
  item,
  matmul,
  mul,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { inv, solve } from '../linalg/index.ts'
import * as I from './index.ts'

/** A deterministic pseudo-random sequence in [0, 1). */
function sequence(seed: number): () => number {
  let state = seed
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648
    return state / 2147483648
  }
}

interface Problem {
  readonly x: number[]
  readonly y: number[]
  readonly w: number[]
}

/** Irregular points, a smooth signal with noise, and weights between 0.3 and 3. */
function problem(n: number, seed: number): Problem {
  const rnd = sequence(seed)
  const x: number[] = []
  let at = 0
  for (let i = 0; i < n; i++) {
    at += 0.2 + rnd()
    x.push(at)
  }
  const y = x.map((v) => Math.sin((4 * v) / at) + 0.3 * (rnd() - 0.5))
  const w = x.map(() => 0.3 + 2.7 * rnd())
  return { x, y, w }
}

/** The dense route: the smoother matrix S = (W + lam K)^-1 W with K = Q R^-1 Q^T, as an [n, n] tensor. */
function denseSmoother(x: number[], w: number[], lam: number): Tensor {
  const n = x.length
  const p = n - 2
  const h = x.slice(1).map((v, i) => v - (x[i] as number))
  const q = Array.from({ length: n }, () => Array.from({ length: p }, () => 0))
  const r = Array.from({ length: p }, () => Array.from({ length: p }, () => 0))
  for (let j = 0; j < p; j++) {
    const h0 = h[j] as number
    const h1 = h[j + 1] as number
    ;(q[j] as number[])[j] = 1 / h0
    ;(q[j + 1] as number[])[j] = -1 / h0 - 1 / h1
    ;(q[j + 2] as number[])[j] = 1 / h1
    ;(r[j] as number[])[j] = (h0 + h1) / 3
    if (j + 1 < p) {
      ;(r[j] as number[])[j + 1] = h1 / 6
      ;(r[j + 1] as number[])[j] = h1 / 6
    }
  }
  const qt = tensor(q)
  const k = matmul(matmul(qt, inv(tensor(r))), transpose(qt))
  const weights = w.map((wi, i) => w.map((_, j) => (i === j ? wi : 0)))
  const lhs = add(mul(k, lam), tensor(weights))
  return solve(lhs, tensor(weights)) as Tensor
}

/** The dense fit at a penalty: fitted values, the GCV score and the trace of S. */
function denseFit(p: Problem, lam: number): { fitted: number[]; gcv: number; df: number } {
  const n = p.x.length
  const s = denseSmoother(p.x, p.w, lam)
  const rows = toArray(s) as number[][]
  const fitted = rows.map((row) => row.reduce((acc, v, j) => acc + v * (p.y[j] as number), 0))
  const rss = fitted.reduce((acc, f, i) => acc + (p.w[i] as number) * ((p.y[i] as number) - f) ** 2, 0)
  const df = rows.reduce((acc, row, i) => acc + (row[i] as number), 0)
  return { fitted, gcv: rss / n / (1 - df / n) ** 2, df }
}

/** The old search: golden section on log10 lam, scoring each penalty with the dense route. */
function denseSearch(p: Problem): number {
  const n = p.x.length
  const scale = Math.log10(((p.x[n - 1] as number) - (p.x[0] as number)) ** 3 / n)
  let a = scale - 12
  let b = scale + 6
  const phi = (Math.sqrt(5) - 1) / 2
  let c = b - phi * (b - a)
  let d = a + phi * (b - a)
  let fc = denseFit(p, 10 ** c).gcv
  let fd = denseFit(p, 10 ** d).gcv
  for (let it = 0; it < 80 && b - a > 1e-6; it++) {
    if (fc < fd) {
      b = d
      d = c
      fd = fc
      c = b - phi * (b - a)
      fc = denseFit(p, 10 ** c).gcv
    } else {
      a = c
      c = d
      fc = fd
      d = a + phi * (b - a)
      fd = denseFit(p, 10 ** d).gcv
    }
  }
  return 10 ** ((a + b) / 2)
}

const fittedOf = (p: Problem, options: { lam?: number; w?: number[] }): number[] =>
  toFlat(I.makeSmoothingSpline(p.x, p.y, options).spline.evaluate(p.x) as Value)

describe('the Reinsch smoothing spline against the dense route', () => {
  for (const n of [5, 6, 12, 40]) {
    it(`fitted values, degrees of freedom and GCV agree at n = ${n}`, () => {
      const p = problem(n, 100 + n)
      for (const lam of [1e-3, 0.1, 10, 1e3]) {
        const dense = denseFit(p, lam)
        const fit = I.makeSmoothingSpline(p.x, p.y, { w: p.w, lam })
        const fitted = toFlat(fit.spline.evaluate(p.x) as Value)
        expect(
          maxOf(fitted.map((v, i) => Math.abs(v - (dense.fitted[i] as number)))),
          `fit at lam ${lam}`,
        ).toBeLessThan(1e-9)
        expect(fit.degreesOfFreedom, `df at lam ${lam}`).toBeCloseTo(dense.df, 9)
        expect(Math.abs(fit.gcv / dense.gcv - 1), `gcv at lam ${lam}`).toBeLessThan(1e-8)
        expect(fit.lam).toBe(lam)
      }
    })
  }

  it('agrees for a fixed penalty at n = 200', () => {
    const p = problem(200, 7)
    const dense = denseFit(p, 3.7)
    const fit = I.makeSmoothingSpline(p.x, p.y, { w: p.w, lam: 3.7 })
    const fitted = toFlat(fit.spline.evaluate(p.x) as Value)
    expect(maxOf(fitted.map((v, i) => Math.abs(v - (dense.fitted[i] as number))))).toBeLessThan(1e-9)
    expect(fit.degreesOfFreedom).toBeCloseTo(dense.df, 9)
    expect(Math.abs(fit.gcv / dense.gcv - 1)).toBeLessThan(1e-8)
  })

  it('chooses the penalty of the dense search (GCV), with the same fit', () => {
    for (const [n, seed] of [
      [45, 4],
      [60, 2],
      [100, 6],
    ] as const) {
      const p = problem(n, seed)
      const lam = denseSearch(p)
      const fit = I.makeSmoothingSpline(p.x, p.y, { w: p.w })
      // Both searches stop with the bracket 1e-6 wide in log10 lam, but the score is flat to rounding there, so the last
      // comparisons are decided by the last bits and the two penalties differ in about the sixth digit of log10 lam.
      expect(Math.abs(Math.log10(fit.lam) - Math.log10(lam)), `log10 lam at n = ${n}`).toBeLessThan(1e-4)
      const dense = denseFit(p, lam)
      const fitted = toFlat(fit.spline.evaluate(p.x) as Value)
      expect(maxOf(fitted.map((v, i) => Math.abs(v - (dense.fitted[i] as number))))).toBeLessThan(1e-5)
      expect(Math.abs(fit.gcv / dense.gcv - 1)).toBeLessThan(1e-10)
      expect(Math.abs(fit.degreesOfFreedom - dense.df)).toBeLessThan(1e-4)
    }
  })

  it('weights act as in the dense route (unit weights are the default)', () => {
    const p = problem(25, 3)
    const ones = p.x.map(() => 1)
    expect(fittedOf(p, { lam: 0.5, w: ones })).toEqual(fittedOf(p, { lam: 0.5 }))
    expect(fittedOf(p, { lam: 0.5, w: p.w })).not.toEqual(fittedOf(p, { lam: 0.5 }))
  })

  it('never penalises a straight line and interpolates without a penalty', () => {
    const x = [0, 0.5, 1.5, 2, 3.5, 4, 5.5, 6]
    const line = x.map((v) => 2 * v - 1)
    const fit = I.makeSmoothingSpline(x, line, { lam: 1e4 })
    expect(
      maxOf(toFlat(fit.spline.evaluate(x) as Value).map((v, i) => Math.abs(v - (line[i] as number)))),
    ).toBeLessThan(1e-9)
    expect(fit.degreesOfFreedom).toBeGreaterThan(2 - 1e-9)
    expect(fit.degreesOfFreedom).toBeLessThan(2.01)
    const rough = x.map((_, i) => (i % 2 === 0 ? 1 : -1))
    const exact = I.makeSmoothingSpline(x, rough, { lam: 0 })
    expect(toFlat(exact.spline.evaluate(x) as Value)).toEqual(rough.map((v) => expect.closeTo(v, 12)))
    expect(exact.degreesOfFreedom).toBeCloseTo(x.length, 12)
  })

  it('stays differentiable in the data: the derivative is the smoother matrix at the penalty', () => {
    const p = problem(30, 11)
    const queries = [0.7, 2.2, 4.1, 6.3]
    const c = [0.5, -1, 2, 1]
    const value = (build: (y: Value) => { spline: { evaluate: (q: number[]) => Value } }) => (y: Value) =>
      sum(mul(build(y).spline.evaluate(queries), tensor(c)))
    const viaReinsch = value((y) => I.makeSmoothingSpline(p.x, y, { w: p.w, lam: 0.8 }))
    const dense = tensor(toArray(denseSmoother(p.x, p.w, 0.8)) as number[][])
    const viaDense = value((y) => ({ spline: I.cubicSpline(p.x, matmul(dense, y), 'natural') }))
    const g = toFlat(grad(viaReinsch)(tensor(p.y)) as Value)
    const expected = toFlat(grad(viaDense)(tensor(p.y)) as Value)
    expect(maxOf(g.map((v, i) => Math.abs(v - (expected[i] as number))))).toBeLessThan(1e-9)
    // The map is linear in y: a finite difference along any direction is exact.
    const f = (y: number[]): number => toFlat(viaReinsch(tensor(y)))[0] as number
    const direction = p.y.map((_, i) => Math.cos(i))
    const step = f(p.y.map((v, i) => v + (direction[i] as number))) - f(p.y)
    const dot = g.reduce((acc, v, i) => acc + v * (direction[i] as number), 0)
    expect(step).toBeCloseTo(dot, 9)
  })

  it('takes a few thousand points in stride', () => {
    const n = 4000
    const x = Array.from({ length: n }, (_, i) => i / 100)
    const y = x.map((v, i) => Math.sin(v) + 0.2 * Math.sin(1.7 * i * i))
    const fit = I.makeSmoothingSpline(x, y)
    expect(fit.degreesOfFreedom).toBeGreaterThan(2)
    expect(fit.degreesOfFreedom).toBeLessThan(n / 2)
    expect(Number.isFinite(fit.gcv)).toBe(true)
    const fitted = toFlat(fit.spline.evaluate(x) as Value)
    const error = fitted.reduce((acc, v, i) => acc + (v - Math.sin(x[i] as number)) ** 2, 0) / n
    expect(error).toBeLessThan(0.02)
  })

  it('rejects what the system cannot take', () => {
    const p = problem(10, 5)
    const code = (f: () => unknown): string | undefined => {
      try {
        f()
      } catch (e) {
        return e instanceof OmaiError ? e.code : 'other'
      }
      return undefined
    }
    expect(code(() => I.makeSmoothingSpline(p.x, p.y, { w: p.w.map((v, i) => (i === 3 ? 0 : v)) }))).toBe('value')
    expect(code(() => I.makeSmoothingSpline(p.x, p.y, { w: p.w.map((v, i) => (i === 3 ? Number.NaN : v)) }))).toBe(
      'value',
    )
    expect(code(() => I.makeSmoothingSpline(p.x, p.y, { w: p.w.slice(1) }))).toBe('shape')
    expect(code(() => I.makeSmoothingSpline(p.x, p.y, { lam: -1 }))).toBe('value')
    expect(code(() => I.makeSmoothingSpline(p.x, p.y, { lam: Number.NaN }))).toBe('value')
    // Fewer than three points cannot bend at all (four used to be refused too: the request NF-11 lifted that).
    expect(code(() => I.makeSmoothingSpline(p.x.slice(0, 2), p.y.slice(0, 2), { lam: 1 }))).toBe('value')
    expect(code(() => I.makeSmoothingSpline([...p.x.slice(0, 5), 0], p.y.slice(0, 6)))).toBe('value')
    expect(code(() => I.makeSmoothingSpline(p.x, p.y.slice(1)))).toBe('shape')
  })
})

describe('the weights of the observations at a point', () => {
  it('are the responses of the spline to each unit observation', () => {
    const x = [0, 0.4, 1, 1.7, 2, 2.9, 3.5, 4]
    const w = [1, 2, 1, 1, 0.5, 1, 1, 3]
    const y = x.map((v) => Math.sin(2 * v))
    const fit = I.makeSmoothingSpline(x, y, { lam: 0.05, w })
    for (const at of [0.2, 2, 3.7]) {
      const weights = fit.influence(at)
      for (let j = 0; j < x.length; j++) {
        const unit = x.map((_, i) => (i === j ? 1 : 0))
        const alone = item(I.makeSmoothingSpline(x, unit, { lam: 0.05, w }).spline.evaluate(at))
        expect(weights[j]).toBeCloseTo(alone, 12)
      }
      expect(weights.reduce((t, v, j) => t + v * (y[j] ?? 0), 0)).toBeCloseTo(item(fit.spline.evaluate(at)), 12)
    }
  })
})

describe('the smoothing spline on three and four points', () => {
  const small = (n: number): Problem => ({
    x: [0, 0.5, 1.5, 2, 3].slice(0, n),
    y: [1, 3, 2, 4, 1].slice(0, n),
    w: [1, 2, 0.5, 1, 1].slice(0, n),
  })

  for (const n of [3, 4]) {
    it(`agrees with the dense route at n = ${n}`, () => {
      const p = small(n)
      for (const lam of [1e-3, 0.1, 10, 1e3]) {
        const dense = denseFit(p, lam)
        const fit = I.makeSmoothingSpline(p.x, p.y, { w: p.w, lam })
        const fitted = toFlat(fit.spline.evaluate(p.x) as Value)
        expect(
          maxOf(fitted.map((v, i) => Math.abs(v - (dense.fitted[i] as number)))),
          `fit at lam ${lam}`,
        ).toBeLessThan(1e-9)
        expect(fit.degreesOfFreedom, `df at lam ${lam}`).toBeCloseTo(dense.df, 9)
      }
    })

    it(`interpolates as the penalty goes to 0 and is the weighted least-squares line as it grows, at n = ${n}`, () => {
      const p = small(n)
      const tight = toFlat(I.makeSmoothingSpline(p.x, p.y, { w: p.w, lam: 1e-12 }).spline.evaluate(p.x) as Value)
      expect(maxOf(tight.map((v, i) => Math.abs(v - (p.y[i] as number))))).toBeLessThan(1e-6)
      // The weighted least-squares line: slope Sxy / Sxx about the weighted means.
      const sw = p.w.reduce((a, b) => a + b, 0)
      const mx = p.x.reduce((a, v, i) => a + (p.w[i] as number) * v, 0) / sw
      const my = p.y.reduce((a, v, i) => a + (p.w[i] as number) * v, 0) / sw
      const sxy = p.x.reduce((a, v, i) => a + (p.w[i] as number) * (v - mx) * ((p.y[i] as number) - my), 0)
      const sxx = p.x.reduce((a, v, i) => a + (p.w[i] as number) * (v - mx) ** 2, 0)
      const loose = I.makeSmoothingSpline(p.x, p.y, { w: p.w, lam: 1e12 })
      const fitted = toFlat(loose.spline.evaluate(p.x) as Value)
      expect(maxOf(fitted.map((v, i) => Math.abs(v - (my + (sxy / sxx) * ((p.x[i] as number) - mx)))))).toBeLessThan(
        1e-6,
      )
      expect(loose.degreesOfFreedom).toBeCloseTo(2, 6)
    })
  }

  it('chooses the penalty by GCV at four points but asks for one at three, where the score does not depend on it', () => {
    const p = small(4)
    const dense = denseFit(p, I.makeSmoothingSpline(p.x, p.y, { w: p.w }).lam)
    expect(dense.gcv).toBeGreaterThan(0)
    const three = small(3)
    expect(() => I.makeSmoothingSpline(three.x, three.y)).toThrow(/give lam/)
    expect(() => I.makeSmoothingSpline([0, 1], [1, 2], { lam: 1 })).toThrow(expect.objectContaining({ code: 'value' }))
  })

  it('is differentiable in the data at three points', () => {
    const p = small(3)
    const slope = grad((v: Value) => sum(I.makeSmoothingSpline(p.x, v, { lam: 0.3 }).spline.evaluate(1)))(
      tensor(p.y),
    ) as Tensor
    expect(toFlat(slope).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9)
  })
})
