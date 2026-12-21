import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-linear-cases.ts'
import { endOf, failureOf } from '../../testing/runs.ts'
import { matrixView, targetVector } from '../estimator/index.ts'
import { key } from '../random/index.ts'
import { metricSeries } from '../trace/index.ts'
import { linearModel, sgdAlgorithm, sgdLearningRate, sgdRegressor } from './index.ts'

const n = 60
const x = Array.from({ length: n }, (_, i) => [Math.sin(0.7 * i), Math.cos(1.3 * i), Math.sin(2.1 * i + 1)])
const y = x.map((r, i) => 1 + 2 * (r[0] ?? 0) - 1 * (r[1] ?? 0) + 0.01 * Math.sin(9 * i))

describe('sgdLearningRate', () => {
  it('follows the three schedules', () => {
    const o = { eta0: 0.1, powerT: 0.5, alpha: 0.01, t0: 4 }
    expect(sgdLearningRate('constant', 7, o)).toBe(0.1)
    expect(sgdLearningRate('invscaling', 4, o)).toBeCloseTo(0.05, 12)
    // scikit-learn's `_sgd_fast`: eta = 1 / (alpha (optimal_init + t - 1)), so the first example gets 1 / (alpha t0).
    expect(sgdLearningRate('optimal', 6, o)).toBeCloseTo(1 / (0.01 * 9), 12)
    expect(sgdLearningRate('optimal', 1, o)).toBeCloseTo(1 / (0.01 * 4), 12)
  })
})

describe('sgdRegressor', () => {
  it('without a penalty reaches the least-squares fit on a nearly exact linear problem', () => {
    const f = sgdRegressor({ penalty: 'none', learningRate: 'constant', eta0: 0.05, tol: 0, epochs: 400 }).fit(
      { x, y },
      { key: key(0) },
    )
    const ols = linearModel().fit({ x, y })
    f.params.coef.forEach((b, j) => {
      expect(b).toBeCloseTo(ols.params.coef[j] ?? Number.NaN, 1)
    })
    expect(f.params.intercept).toBeCloseTo(ols.params.intercept, 1)
    expect(f.params.epochs).toBe(400)
  })
  it('an L2 penalty shrinks the weights and an L1 penalty gives exact zeros', () => {
    const base = { learningRate: 'constant', eta0: 0.02, tol: 0, epochs: 150 } as const
    const free = sgdRegressor({ ...base, penalty: 'none' }).fit({ x, y }, { key: key(1) })
    const l2 = sgdRegressor({ ...base, penalty: 'l2', alpha: 0.5 }).fit({ x, y }, { key: key(1) })
    const l1 = sgdRegressor({ ...base, penalty: 'l1', alpha: 0.3 }).fit({ x, y }, { key: key(1) })
    const size = (c: readonly number[]): number => c.reduce((a, v) => a + v * v, 0)
    expect(size(l2.params.coef)).toBeLessThan(size(free.params.coef))
    expect(l1.params.coef[2]).toBe(0)
    expect(l1.params.coef.some((v) => v !== 0)).toBe(true)
    expect(Math.abs(l1.params.coef[0] ?? 0)).toBeLessThan(Math.abs(free.params.coef[0] ?? 0))
  })
  it('the Huber and epsilon-insensitive losses resist a wild target that the squared loss follows', () => {
    const bad = y.map((v, i) => (i === 3 ? v + 200 : v))
    const base = { penalty: 'none', learningRate: 'constant', eta0: 0.01, tol: 0, epochs: 200 } as const
    const sq = sgdRegressor({ ...base, loss: 'squared' }).fit({ x, y: bad }, { key: key(2) })
    const hu = sgdRegressor({ ...base, loss: 'huber', epsilon: 0.5 }).fit({ x, y: bad }, { key: key(2) })
    const ep = sgdRegressor({ ...base, loss: 'epsilon', epsilon: 0.05 }).fit({ x, y: bad }, { key: key(2) })
    const err = (f: { params: { intercept: number } }): number => Math.abs(f.params.intercept - 1)
    expect(err(hu)).toBeLessThan(0.5 * err(sq))
    expect(err(ep)).toBeLessThan(0.5 * err(sq))
  })
  it('a session is one epoch per step, stops by the tolerance rule and replays under a key', () => {
    const est = sgdRegressor({ penalty: 'none', learningRate: 'constant', eta0: 0.05, epochs: 300 })
    const s = est.session({ x, y }, { key: key(3), logs: 'all' })
    s.advance()
    const loss = metricSeries(s.run(), 'solver/loss').values
    expect(loss.length).toBe(s.t)
    expect(s.status).toBe('converged')
    expect(s.t).toBeLessThan(300)
    expect(loss.at(-1)).toBeLessThan(loss[0] ?? 0)
    const a = est.fit({ x, y }, { key: key(3) }).params
    const b = est.fit({ x, y }, { key: key(3) }).params
    expect(a).toEqual(b)
    expect(a.epochs).toBe(s.t)
  })
  it('can report the mean of the iterates, and step the L1 part by its subgradient', () => {
    const base = { penalty: 'none' as const, learningRate: 'constant' as const, eta0: 0.05, tol: 0, shuffle: false }
    // Every iterate of two epochs written out, over one feature.
    let w = 0
    let b = 0
    let meanW = 0
    let meanB = 0
    let t = 0
    for (let epoch = 0; epoch < 2; epoch++)
      for (const [i, row] of x.entries()) {
        const g = w * (row[0] ?? 0) + b - (y[i] ?? 0)
        w -= 0.05 * g * (row[0] ?? 0)
        b -= 0.05 * g
        t++
        meanW += (w - meanW) / t
        meanB += (b - meanB) / t
      }
    const first = x.map((r) => [r[0] ?? 0])
    const f = sgdRegressor({ ...base, average: true, epochs: 2 }).fit({ x: first, y }, { key: key(0) }).params
    expect(f.coef[0]).toBeCloseTo(meanW, 12)
    expect(f.intercept).toBeCloseTo(meanB, 12)
    // The subgradient never truncates, so no coefficient lands exactly on zero.
    const options = { ...base, penalty: 'l1' as const, alpha: 0.3, epochs: 30 }
    const truncated = sgdRegressor(options).fit({ x, y }, { key: key(1) }).params.coef
    const plain = sgdRegressor({ ...options, l1: 'subgradient' }).fit({ x, y }, { key: key(1) }).params.coef
    expect(truncated.some((v) => v === 0)).toBe(true)
    expect(plain.every((v) => v !== 0)).toBe(true)
  })

  it('refuses a non-positive learning rate', () => {
    expect(() => sgdRegressor({ eta0: 0 }).fit({ x, y })).toThrow(/eta0/)
  })
})

describe('sgdAlgorithm on a loss that is not finite', () => {
  it('ends diverged at the epoch whose loss overflowed', () => {
    // The failure fixture of the observability table: a step size of 1e9.
    const end = endOf(failureOf(cases, 'sgdAlgorithm'), 100)
    expect(end).toMatchObject({ status: 'diverged', steps: 1, reason: 'objective or state not finite' })
  })

  it('does not take a NaN loss for a plateau, whatever the patience says', () => {
    const data = matrixView(x, 'sgd')
    const target = targetVector(y, 'sgd', n)
    const alg = sgdAlgorithm(data, target, { penalty: 'none', eta0: 1e9, tol: 1e-3, nIterNoChange: 2 })
    expect(endOf(alg, 100).status).toBe('diverged')
  })
})
