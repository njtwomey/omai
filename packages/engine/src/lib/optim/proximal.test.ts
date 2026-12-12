import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, vmap } from '../autodiff/index.ts'
import { isOmaiError } from '../base/index.ts'
import { key, normal } from '../random/index.ts'
import {
  abs,
  add,
  cast,
  div,
  fromStorage,
  lessEqual,
  linspace,
  mul,
  notEqual,
  sin,
  sliceAxis,
  square,
  squeeze,
  stack,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { metricSeries, recorder, tracePolicy } from '../trace/index.ts'
import * as O from './index.ts'

const round = (xs: readonly number[], d = 8): number[] => xs.map((v) => Math.round(v * 10 ** d) / 10 ** d)

describe('proximal operators are differentiable', () => {
  it('soft thresholding, block thresholding and elastic net', () => {
    const x = tensor([1.3, -0.4, 2.2, -1.9])
    expect(checkPrimitive((v) => O.proxL1(v, 0.5), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.proxL2(v, 0.5), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.proxElasticNet(v, 0.5, { l1: 0.3, l2: 2 }), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.proxGroupLasso(v, 0.7, [0, 0, 1, 1]), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.proxHuber(v, 0.5, 1), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.proxLinf(v, 0.5), [x]).passed).toBe(true)
  })

  it('projections onto the simplex, balls and affine sets', () => {
    const x = tensor([0.9, 0.2, -0.3, 0.6])
    expect(checkPrimitive((v) => O.projectSimplex(v), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.projectL1Ball(v, 1), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.projectL2Ball(v, 0.5), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.projectAffine(v, [[1, 1, 0, 2]], [1]), [x]).passed).toBe(true)
    expect(checkPrimitive((v) => O.projectHalfspace(v, [1, -1, 1, 1], 0.2), [x]).passed).toBe(true)
  })

  it('singular value thresholding and PSD projection', () => {
    const m = tensor([
      [3, 1, 0.5],
      [0.2, 2, 0.1],
    ])
    expect(checkPrimitive((v) => O.proxNuclear(v, 0.5), [m], { rtol: 1e-4 }).passed).toBe(true)
    expect(checkPrimitive((v) => O.projectNuclearBall(v, 2), [m], { rtol: 1e-4 }).passed).toBe(true)
  })

  it('one-dimensional total variation in y and lambda', () => {
    const y = tensor([0.1, 0.3, 2.2, 2.0, 2.4, -1, -0.8, 0.5])
    expect(checkPrimitive((v) => O.proxTv1d(v, 0.3), [y]).passed).toBe(true)
    expect(checkPrimitive((v, l) => O.proxTv1d(v, l), [y, tensor(0.3)]).passed).toBe(true)
    // lambda = 0 is the identity; a huge lambda gives the mean.
    expect(toFlat(O.proxTv1d(y, 0))).toEqual(toFlat(y))
    const mean = toFlat(y).reduce((a, b) => a + b, 0) / 8
    expect(round(toFlat(O.proxTv1d(y, 100)))).toEqual(round(new Array(8).fill(mean)))
  })

  it('the Moreau decomposition x = prox_g(x) + prox_{g*}(x)', () => {
    const x = tensor([2, -0.3, 0.7])
    const conj = O.proxConjugate((v, t) => O.proxL1(v, t))
    const both = add(O.proxL1(x, 1), conj(x, 1))
    expect(round(toFlat(both))).toEqual(toFlat(x))
    // The conjugate of |.|_1 is the indicator of the infinity ball: its prox clips to [-1, 1].
    expect(round(toFlat(conj(x, 1)))).toEqual([1, -0.3, 0.7])
  })

  it('projections land in their sets and fix their members', () => {
    const x = normal(key(3), [9])
    const p = toFlat(O.projectSimplex(x, 2))
    expect(Math.abs(p.reduce((a, b) => a + b, 0) - 2)).toBeLessThan(1e-12)
    expect(p.every((v) => v >= 0)).toBe(true)
    expect(round(toFlat(O.projectSimplex(p, 2)), 12)).toEqual(round(p, 12))
    const b = toFlat(O.projectL1Ball(x, 0.5))
    expect(b.reduce((a, v) => a + Math.abs(v), 0)).toBeCloseTo(0.5, 12)
    expect(toFlat(O.projectL1Ball([0.1, -0.1], 1))).toEqual([0.1, -0.1])
    expect(() => O.projectSimplex([1], 0)).toThrow()
    // An entry that ties with the threshold up to rounding stays out of both the support and its count.
    for (const lead of [0.5416666666666666, 0.04166666666666669 + 0.5]) {
      const tied = toFlat(O.projectSimplex([lead, 0.7916666666666666, 0.16666666666666666]))
      expect(round(tied, 12)).toEqual([0.375, 0.625, 0])
    }
  })

  it('TV-2D rejects traced images and vectors', () => {
    expect(() => O.proxTv2d([1, 2], 1)).toThrow()
    try {
      grad((v: Value) => sum(O.proxTv2d(v, 0.1)))(
        tensor([
          [1, 2],
          [3, 4],
        ]),
      )
    } catch (e) {
      expect(isOmaiError(e, 'not-differentiable')).toBe(true)
    }
  })
})

describe('proximal and splitting methods', () => {
  it('ISTA traces the objective, the gradient mapping and the backtracking', () => {
    const rec = recorder()
    const f = (x: unknown): Value => sum(square(sub(x as Value, tensor([3, -2, 0.2]))))
    const r = O.ista(f, (x, t) => O.proxL1(x, t), [0, 0, 0], {
      g: (x) => sum(abs(x)),
      tracer: rec,
      policy: tracePolicy({}),
    })
    expect(round(toFlat(r.x as Value))).toEqual([2.5, -1.5, 0])
    const loss = metricSeries(rec.run(), 'loss').values
    expect(loss.every((v, i) => i === 0 || v <= (loss[i - 1] ?? Infinity) + 1e-12)).toBe(true)
    expect(metricSeries(rec.run(), 'trials').values.length).toBeGreaterThan(0)
  })

  it('FISTA needs fewer iterations than ISTA on an ill-conditioned problem', () => {
    const d = tensor([1, 10, 100])
    const f = (x: unknown): Value => mul(sum(mul(d, square(sub(x as Value, 1)))), 0.5)
    const prox = (x: Value, t: number): Value => O.proxL1(x, 0.5 * t)
    const a = O.ista(f, prox, [0, 0, 0], { tol: 1e-12, stepSize: 0.01 })
    const b = O.fista(f, prox, [0, 0, 0], { tol: 1e-12, stepSize: 0.01, restart: 'function' })
    expect(round(toFlat(b.x as Value), 6)).toEqual(round(toFlat(a.x as Value), 6))
    expect(b.steps).toBeLessThan(a.steps)
  })

  it('ADMM by proximal operators and consensus agree with the closed form', () => {
    const r = O.admmProx(
      (v, t) => add(div(sub(v, 3), 1 + t), 3),
      (v, t) => O.proxL1(v, t),
      [0, 0],
      { adaptiveRho: true, relaxation: 1.6 },
    )
    expect(r.converged).toBe(true)
    expect(round(toFlat(r.z))).toEqual([2, 2])
    const terms = [1, 2, 6].map(
      (a): O.Prox =>
        (v, t) =>
          div(add(v, a * t), 1 + t),
    )
    const c = O.consensusAdmm(terms, [0], { proxG: (v, t) => O.proxL1(v, t) })
    // argmin sum (x - a_i)^2 / 2 + |x| = mean - 1/3.
    expect(round(toFlat(c.z), 6)).toEqual([round([3 - 1 / 3], 6)[0]])
  })

  it('Chambolle-Pock denoises an image like the TV prox', () => {
    const m = 4
    const n = 4
    const img = fromStorage(
      Float64Array.from({ length: 16 }, (_, i) => (i % 4 < 2 ? 0 : 2) + 0.1 * Math.sin(i)),
      [m, n],
      'float64',
    )
    const lambda = 0.3
    // K: the forward-difference gradient with zero beyond the boundary, stacked [rows; cols].
    const grad2 = (x: Value): Value => {
      const a = toFlat(x)
      const out = new Float64Array(2 * m * n)
      for (let i = 0; i < m; i++)
        for (let j = 0; j < n; j++) {
          out[i * n + j] = i < m - 1 ? (a[(i + 1) * n + j] ?? 0) - (a[i * n + j] ?? 0) : 0
          out[m * n + i * n + j] = j < n - 1 ? (a[i * n + j + 1] ?? 0) - (a[i * n + j] ?? 0) : 0
        }
      return fromStorage(out, [2 * m * n], 'float64')
    }
    const gradT = (y: Value): Value => {
      const b = toFlat(y)
      const out = new Float64Array(m * n)
      for (let i = 0; i < m; i++)
        for (let j = 0; j < n; j++) {
          const r = b[i * n + j] ?? 0
          const c = b[m * n + i * n + j] ?? 0
          if (i < m - 1) {
            out[(i + 1) * n + j] = (out[(i + 1) * n + j] ?? 0) + r
            out[i * n + j] = (out[i * n + j] ?? 0) - r
          }
          if (j < n - 1) {
            out[i * n + j + 1] = (out[i * n + j + 1] ?? 0) + c
            out[i * n + j] = (out[i * n + j] ?? 0) - c
          }
        }
      return fromStorage(out, [m * n], 'float64')
    }
    const b = Float64Array.from((img as Tensor).data)
    const r = O.chambollePock(
      {
        K: { shape: [2 * m * n, m * n], matvec: grad2, rmatvec: gradT },
        proxG: (x, t) => div(add(x, mul(fromStorage(b, [16], 'float64'), t)), 1 + t),
        // F* is the indicator of the pointwise ball of radius lambda: project each (row, col) pair.
        proxFConjugate: (y) => {
          const v = toFlat(y)
          const out = Float64Array.from(v)
          for (let k = 0; k < m * n; k++) {
            const s = Math.max(1, Math.hypot(v[k] ?? 0, v[m * n + k] ?? 0) / lambda)
            out[k] = (v[k] ?? 0) / s
            out[m * n + k] = (v[m * n + k] ?? 0) / s
          }
          return fromStorage(out, [2 * m * n], 'float64')
        },
      },
      new Float64Array(16),
      { tol: 1e-10, maxIterations: 50000 },
    )
    const tv = toFlat(O.proxTv2d(img, lambda, { maxIterations: 20000, tol: 1e-14 }))
    expect(round(toFlat(r.x as Value), 5)).toEqual(round(tv, 5))
  })
})

describe('non-convex thresholding: SCAD, MCP and hard thresholding', () => {
  // Each prox against the minimiser of t p(u) + (u - x)^2 / 2 over a grid of u (step 1e-3), with the penalties of
  // Fan and Li (2001) and Zhang (2010) written out entry by entry, and the l0 penalty (lambda^2 / 2) 1[u != 0].
  const grid = linspace(-8, 8, 16001)
  const brute = (x: number, t: number, penalty: (u: Value) => Value): number => {
    const objective = toFlat(add(mul(penalty(grid), t), div(square(sub(grid, x)), 2)))
    let best = 0
    for (let i = 1; i < objective.length; i++) if ((objective[i] ?? 0) < (objective[best] ?? 0)) best = i
    return toFlat(grid)[best] ?? Number.NaN
  }
  // The penalties entry by entry with lambda = 1 (the summed forms are scadPenalty and mcpPenalty of omai-engine/losses).
  const scad = (u: Value): Value =>
    where(
      lessEqual(abs(u), 1),
      abs(u),
      where(lessEqual(abs(u), 3.7), div(sub(sub(mul(abs(u), 2 * 3.7), square(u)), 1), 2 * 2.7), (1 * 4.7) / 2),
    )
  const mcp = (u: Value): Value => where(lessEqual(abs(u), 3), sub(abs(u), div(square(u), 6)), 1.5)
  const xs = [-6, -3.1, -2.2, -1.3, -0.4, 0, 0.7, 1.6, 2.5, 3.4, 5.5]
  it('each is the minimiser of its penalised distance, at unit and smaller steps', () => {
    for (const t of [1, 0.5]) {
      const l0 = (u: Value): Value => mul(cast(notEqual(u, 0), 'float64'), 0.5)
      const got = {
        scad: toFlat(O.proxScad(xs, t, 1, 3.7)),
        mcp: toFlat(O.proxMcp(xs, t, 1, 3)),
        hard: toFlat(O.proxHardThreshold(xs, t, 1)),
      }
      for (const [i, x] of xs.entries()) {
        expect(Math.abs((got.scad[i] ?? 0) - brute(x, t, scad)), `scad t=${t} x=${x}`).toBeLessThan(2e-3)
        expect(Math.abs((got.mcp[i] ?? 0) - brute(x, t, mcp)), `mcp t=${t} x=${x}`).toBeLessThan(2e-3)
        expect(Math.abs((got.hard[i] ?? 0) - brute(x, t, l0)), `hard t=${t} x=${x}`).toBeLessThan(2e-3)
      }
    }
  })
  it('are the published rules at unit step and refuse a step beyond convexity', () => {
    // Fan and Li (2.8) with a = 3.7, lambda = 1: soft below 2, ((a - 1) x - a sign x) / (a - 2) to a, x beyond.
    expect(round(toFlat(O.proxScad([1.5, 3, -5], 1, 1)))).toEqual(round([0.5, (2.7 * 3 - 3.7) / 1.7, -5]))
    // Zhang's firm thresholding with gamma = 3: (|x| - 1)_+ / (1 - 1 / 3) to 3, x beyond.
    expect(round(toFlat(O.proxMcp([0.5, 2.5, 3.5], 1, 1)))).toEqual(round([0, 1.5 / (2 / 3), 3.5]))
    expect(toFlat(O.proxHardThreshold([0.9, 1, 1.1, -2], 1, 1))).toEqual([0, 0, 1.1, -2])
    expect(() => O.proxScad([1], 3, 1, 3.7)).toThrow(/a > 1 \+ t/)
    expect(() => O.proxMcp([1], 3, 1, 3)).toThrow(/gamma > t/)
  })
})

// The gradients of the examples added in order from zero, as the per-example loop of vmap added them.
function inOrder(vs: readonly Value[]): number[] {
  const acc = new Float64Array(toFlat(vs[0] as Value).length)
  for (const v of vs)
    toFlat(v).forEach((x, j) => {
      acc[j] = (acc[j] as number) + x
    })
  return Array.from(acc)
}

// The batch rule of the 1-D TV prox (autodiff review AT-9): the signals of a batch as rows of one call, with one weight
// for all or one per example, and the values and gradients of the per-example loop, bit for bit.
describe('proxTv1d under vmap', () => {
  const ys = tensor([
    [0, 0.1, 4, 4.2, 3.9, -1, -1.1, 2],
    [1, 1, 1, 5, 5, 5, 0, 0],
    [-2, 3, -2, 3, -2, 3, -2, 3],
  ])
  const lam = tensor(0.7)
  const lams = tensor([0.1, 0.5, 2])
  const row = (v: Value, i: number): Value => squeeze(sliceAxis(v, 0, i, i + 1), 0)
  const each = (f: (i: number) => Value): Value[] => [0, 1, 2].map(f)
  it('denoises a batch of signals as the loop did', () => {
    expect(toFlat(vmap((y: Value) => O.proxTv1d(y, lam))(ys))).toEqual(
      toFlat(stack(each((i) => O.proxTv1d(row(ys, i), lam)))),
    )
    expect(toFlat(vmap((y: Value, l: Value) => O.proxTv1d(y, l))(ys, lams))).toEqual(
      toFlat(stack(each((i) => O.proxTv1d(row(ys, i), row(lams, i))))),
    )
  })
  it('gives the gradients of the loop, for the signals and for a shared weight', () => {
    const loss = (y: Value, l: Value): Value => sum(sin(O.proxTv1d(y, l)))
    const gy = grad((m: Value) => sum(vmap((y: Value) => loss(y, lam))(m)))(ys)
    expect(toFlat(gy)).toEqual(toFlat(stack(each((i) => grad((y: Value) => loss(y, lam))(row(ys, i))))))
    const gl = grad((l: Value) => sum(vmap((y: Value) => loss(y, l))(ys)))(lam)
    expect(Array.from(toFlat(gl))).toEqual(inOrder(each((i) => grad((l: Value) => loss(row(ys, i), l))(lam))))
    const perExample = grad((l: Value) => sum(vmap((y: Value, w: Value) => loss(y, w))(ys, l)))(lams)
    expect(toFlat(perExample)).toEqual(
      toFlat(stack(each((i) => grad((l: Value) => loss(row(ys, i), l))(row(lams, i))))),
    )
  })
})
