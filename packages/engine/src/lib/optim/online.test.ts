import { describe, expect, it } from 'vitest'
import { maxOf, toRows } from '../base/index.ts'
import { key, uniform } from '../random/index.ts'
import { square, sub, sum, type Tensor, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { metricSeries, recorder } from '../trace/index.ts'
import * as O from './index.ts'

/** The plays of a run as rows of plain numbers. */
const playRows = (r: O.OnlineResult): number[][] =>
  toRows(toFlat(r.plays), r.plays.shape[0] ?? 0, r.plays.shape[1] ?? 0)

const T = 200
const n = 5
const lossMatrix = uniform(key(3), [T, n]) as Tensor
// Expert 2 is better on average.
const biased = toArray(lossMatrix) as number[][]
for (const row of biased) row[2] = (row[2] ?? 0) * 0.5

describe('prediction with expert advice', () => {
  it('Hedge keeps its regret below ln n / eta + eta T / 8', () => {
    const eta = Math.sqrt((8 * Math.log(n)) / T)
    const r = O.runOnline(O.hedge({ learningRate: eta }), O.linearLosses(biased), { dim: n, experts: true })
    const bound = Math.log(n) / eta + (eta * T) / 8
    expect(maxOf(toFlat(r.regret))).toBeLessThanOrEqual(bound)
    expect(toFlat(r.regret).at(-1)).toBeCloseTo(r.cumulativeLoss - r.comparatorLoss, 12)
    // the anytime rate also has sublinear regret
    const anytime = O.runOnline(O.hedge(), O.linearLosses(biased), { dim: n, experts: true })
    expect((toFlat(anytime.regret).at(-1) ?? Infinity) / T).toBeLessThan(0.15)
  })

  it('Hedge and exponentiated gradient agree on linear losses with a constant rate', () => {
    const a = O.runOnline(O.hedge({ learningRate: 0.3 }), O.linearLosses(biased.slice(0, 30)), { dim: n })
    const b = O.runOnline(O.exponentiatedGradient({ learningRate: 0.3 }), O.linearLosses(biased.slice(0, 30)), {
      dim: n,
    })
    const other = playRows(b)
    for (const [t, p] of playRows(a).entries())
      for (const [i, v] of p.entries()) expect(v).toBeCloseTo(other[t]?.[i] ?? 0, 12)
  })

  it('records the regret in the trace', () => {
    const rec = recorder()
    O.runOnline(O.hedge({ learningRate: 0.5 }), O.linearLosses(biased.slice(0, 10)), {
      dim: n,
      experts: true,
      tracer: rec,
    })
    expect(metricSeries(rec.run(), 'regret').values).toHaveLength(11)
  })
})

describe('online convex optimisation', () => {
  // f_t(x) = |x - z_t|^2 with targets z_t in [-1, 1]^2; the best fixed point is their mean.
  const zs = toArray(uniform(key(9), [T, 2], { low: -1, high: 1 })) as number[][]
  const losses: O.OnlineLoss[] = zs.map((z) => (x: Value) => sum(square(sub(x, tensor(z)))))
  const mean = [0, 1].map((k) => zs.reduce((a, z) => a + (z[k] ?? 0), 0) / T)

  it('online gradient descent meets its regret bound against the best fixed point', () => {
    // D = 2 sqrt 2 (diameter of the ball of radius sqrt 2), G <= 2 (|x| + |z|) <= 4 sqrt 2.
    const D = 2 * Math.SQRT2
    const G = 4 * Math.SQRT2
    const eta = D / (G * Math.sqrt(T))
    const r = O.runOnline(O.onlineGradientDescent({ learningRate: eta, radius: Math.SQRT2 }), losses, {
      dim: 2,
      comparator: mean,
    })
    expect(toFlat(r.regret).at(-1) ?? Infinity).toBeLessThanOrEqual((D * D) / (2 * eta) + (eta * G * G * T) / 2)
    for (const p of playRows(r)) expect(Math.hypot(p[0] ?? 0, p[1] ?? 0)).toBeLessThanOrEqual(Math.SQRT2 + 1e-12)
  })

  it('online Newton step has logarithmic-order regret on exp-concave losses', () => {
    const r = O.runOnline(O.onlineNewtonStep({ gamma: 0.5, epsilon: 1, radius: Math.SQRT2 }), losses, {
      dim: 2,
      comparator: mean,
    })
    expect(toFlat(r.regret).at(-1) ?? Infinity).toBeLessThan(10 * Math.log(T))
    for (const p of playRows(r)) expect(Math.hypot(p[0] ?? 0, p[1] ?? 0)).toBeLessThanOrEqual(Math.SQRT2 + 1e-9)
  })

  it('FTRL with a quadratic regulariser plays the scaled negative gradient sum', () => {
    const l = O.ftrl({ learningRate: 0.25 })
    let s = l.init(2)
    s = l.update(s, new Float64Array([1, 2]), 1)
    s = l.update(s, new Float64Array([3, -2]), 2)
    expect(Array.from(l.play(s))).toEqual([-1, 0])
    const r = O.runOnline(O.ftrl({ learningRate: (t) => 0.5 / Math.sqrt(t), radius: Math.SQRT2 }), losses, {
      dim: 2,
      comparator: mean,
    })
    expect((toFlat(r.regret).at(-1) ?? Infinity) / T).toBeLessThan(0.1)
  })

  it('exponentiated gradient optimises a convex loss over the simplex', () => {
    const target = tensor([0.2, 0.5, 0.3])
    const f: O.OnlineLoss = (x) => sum(square(sub(x, target)))
    const r = O.runOnline(O.exponentiatedGradient({ learningRate: 0.5 }), Array(300).fill(f), { dim: 3 })
    const last = playRows(r).at(-1) ?? [0, 0, 0]
    for (const [i, v] of [0.2, 0.5, 0.3].entries()) expect(last[i]).toBeCloseTo(v, 4)
    expect(Number.isNaN(toFlat(r.regret)[0])).toBe(true)
  })
})

describe('starting point and linear losses', () => {
  it('starts online gradient descent at 0 by default, at a given point, or at the projection of 0', () => {
    const plain = O.onlineGradientDescent({ learningRate: 0.5 })
    expect(Array.from(plain.init(3).x)).toEqual([0, 0, 0])
    const simplex = (x: Float64Array): Float64Array => Float64Array.from(toFlat(O.projectSimplex(x)))
    // Without a start the first play is 0, which the simplex does not contain (the old behaviour is kept).
    expect(Array.from(O.onlineGradientDescent({ project: simplex }).init(3).x)).toEqual([0, 0, 0])
    const projected = O.onlineGradientDescent({ project: simplex, start: 'project' })
    for (const v of projected.init(4).x) expect(v).toBeCloseTo(0.25, 12)
    // A given start is projected too: onto the ball, and onto the simplex.
    expect(Array.from(O.onlineGradientDescent({ radius: 1, start: [3, 4] }).init(2).x)).toEqual([
      0.6000000000000001, 0.8,
    ])
    expect(Array.from(O.onlineGradientDescent({ project: simplex, start: [0.5, 0.2, 0.3] }).init(3).x)).toEqual([
      0.5, 0.2, 0.3,
    ])
    // The step from the projected start stays feasible.
    const next = projected.update(projected.init(3), Float64Array.from([1, 0, -1]), 1)
    expect(next.x.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
    expect(() => O.onlineGradientDescent({ start: [1, 2] }).init(3)).toThrow(/start has 2 entries/)
  })

  it('gives every expert loss from the coefficients of a linear loss, without calling the loss once per expert', () => {
    const rows = [
      [0.2, 0.9, 0.4],
      [0.7, 0.1, 0.5],
      [0.3, 0.3, 0.8],
      [0.6, 0.2, 0.1],
    ]
    const losses = O.linearLosses(rows)
    expect(toArray(losses[1]?.coefficients as Tensor)).toEqual(rows[1])
    // The same rounds as plain functions (no coefficients) and as counted functions that keep them.
    let withCoefficients = 0
    let without = 0
    const counted = losses.map((f) =>
      Object.assign(
        (x: Value): Value => {
          withCoefficients++
          return f(x)
        },
        { coefficients: f.coefficients as Tensor },
      ),
    )
    const plain = losses.map((f) => (x: Value): Value => {
      without++
      return f(x)
    })
    const a = O.runOnline(O.hedge({ learningRate: 0.5 }), counted, { dim: 3, experts: true })
    const b = O.runOnline(O.hedge({ learningRate: 0.5 }), plain, { dim: 3, experts: true })
    expect(toFlat(a.regret)).toEqual(toFlat(b.regret))
    expect(toFlat(a.plays)).toEqual(toFlat(b.plays))
    expect(a.comparatorLoss).toBe(b.comparatorLoss)
    // The best expert in hindsight is expert 2 (column sums 1.8, 1.5, 1.8: expert 1).
    expect(a.comparatorLoss).toBeCloseTo(1.5, 12)
    // The plain functions are called once per expert more, per round.
    expect(without - withCoefficients).toBe(rows.length * 3)
  })

  it('runs 256 experts for 100 rounds on the coefficients', () => {
    const experts = 256
    const matrix = uniform(key(5), [100, experts]) as Tensor
    const result = O.runOnline(O.hedge({ learningRate: 0.2 }), O.linearLosses(matrix), { dim: experts, experts: true })
    const columns = toRows(toFlat(matrix), 100, experts)
    const best = Math.min(
      ...Array.from({ length: experts }, (_, i) => columns.reduce((s, row) => s + (row[i] ?? 0), 0)),
    )
    expect(result.comparatorLoss).toBeCloseTo(best, 9)
  })
})
