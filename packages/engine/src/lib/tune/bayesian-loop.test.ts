import { describe, expect, it } from 'vitest'
import { argmaxOf, argminOf, varianceOf } from '../base/index.ts'
import { asTensor, toFlat } from '../tensor/index.ts'
import { iterate, runAlgorithm } from '../trace/index.ts'
import {
  type BayesianOptimisationState,
  bayesianOptimisationAlgorithm,
  expectedImprovement,
  fitGpSurrogate,
  gpSurrogate,
  lowerConfidenceBound,
  ucbBeta,
} from './index.ts'

// The Forrester function on [0, 1]: minimum -6.02074 at x = 0.75725 (Forrester, Sobester and Keane 2008).
const forrester = (x: readonly number[]): number => {
  const v = x[0] ?? 0
  return (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
}
const unit = { lo: [0], hi: [1] }

function last(alg: ReturnType<typeof bayesianOptimisationAlgorithm>, steps: number): BayesianOptimisationState {
  return runAlgorithm(alg, { maxSteps: steps, seed: 0 }).state
}

describe('bayesianOptimisationAlgorithm', () => {
  it('holds the posterior of its observations, the acquisition on the grid and its maximiser', () => {
    const kernel = { lengthScales: [0.15], kernelScale: 20, noise: 1e-6 }
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 101, kernel }), 3)
    expect(s.t).toBe(3)
    expect(s.evaluations).toBe(7)
    expect(s.y).toEqual(s.x.map((p) => forrester(p)))
    const want = gpSurrogate(s.x, s.y, kernel).predict(s.grid)
    expect(s.mean.map((v, i) => Math.abs(v - (want.mean[i] ?? 0))).every((d) => d < 1e-10)).toBe(true)
    expect(s.sd.map((v, i) => Math.abs(v - (want.std[i] ?? 0))).every((d) => d < 1e-10)).toBe(true)
    expect(s.best).toBe(Math.min(...s.y))
    const ei = toFlat(expectedImprovement(asTensor(s.mean), asTensor(s.sd), s.best))
    expect(s.acquisition.map((v, i) => Math.abs(v - (ei[i] ?? 0))).every((d) => d < 1e-12)).toBe(true)
    expect(s.nextIndex).toBe(argmaxOf(s.acquisition))
    expect(s.next).toEqual(s.grid[s.nextIndex])
  })

  it('finds the minimum of the Forrester function with expected improvement', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4 }), 10)
    expect(s.best).toBeLessThan(-5.95)
    expect(Math.abs((s.bestX[0] ?? 0) - 0.75725)).toBeLessThan(0.02)
  })

  it('widens the lower confidence bound on the Srinivas schedule', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, {
      init: 3,
      grid: 51,
      acquisition: 'ucb',
      beta: 'srinivas',
    })
    const states = Array.from(iterate(alg, { maxSteps: 2, seed: 1 }), (x) => x.state)
    for (const s of states) {
      expect(s.beta).toBeCloseTo(ucbBeta(s.t + 1, { candidates: 51 }), 12)
      const bound = toFlat(lowerConfidenceBound(asTensor(s.mean), asTensor(s.sd), Math.sqrt(s.beta ?? 0)))
      expect(s.acquisition.map((v, i) => Math.abs(v + (bound[i] ?? 0))).every((d) => d < 1e-12)).toBe(true)
    }
    expect(states[1]?.beta ?? 0).toBeGreaterThan(states[0]?.beta ?? 0)
  })

  it('proposes the minimiser of a posterior draw under Thompson sampling', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 81, acquisition: 'thompson' }), 1)
    const draw = s.draw ?? []
    expect(draw).toHaveLength(81)
    expect(s.nextIndex).toBe(argminOf(draw))
    expect(s.acquisition).toEqual(draw.map((v) => -v))
  })

  it('keeps the sampled minima of max-value entropy search, none above the best value', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 81, acquisition: 'mes' }), 1)
    expect(s.maxValues).toHaveLength(10)
    expect((s.maxValues ?? []).every((v) => v <= s.best)).toBe(true)
    expect(s.acquisition.every((v) => v >= 0)).toBe(true)
  })

  it('refines the best grid point by L-BFGS-B, staying in the box', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 21, search: 'lbfgsb' }), 2)
    expect(s.nextIndex === -1 || s.nextIndex === argmaxOf(s.acquisition)).toBe(true)
    expect((s.next[0] ?? -1) >= 0 && (s.next[0] ?? 2) <= 1).toBe(true)
  })

  it('holds a given noise fixed (in the units of the standardised objective)', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 5, grid: 21, noise: 0.5 }), 0)
    expect(s.hyper.noise).toBeCloseTo(0.5 / varianceOf(s.y), 12)
  })

  it('resumes exactly: a run in one go and a run stepped by hand see the same points', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 3, grid: 41 })
    const once = runAlgorithm(alg, { maxSteps: 3, seed: 7 }).state
    const stepped = Array.from(iterate(alg, { maxSteps: 3, seed: 7 })).at(-1)?.state
    expect(stepped?.x).toEqual(once.x)
  })

  it('works over a box in two dimensions (Branin, minimum 0.397887)', () => {
    const branin = ([a = 0, b = 0]: readonly number[]): number =>
      (b - (5.1 / (4 * Math.PI ** 2)) * a * a + (5 / Math.PI) * a - 6) ** 2 +
      10 * (1 - 1 / (8 * Math.PI)) * Math.cos(a) +
      10
    const s = last(bayesianOptimisationAlgorithm(branin, { lo: [-5, 0], hi: [10, 15] }, { grid: 21 }), 12)
    expect(s.grid).toHaveLength(441)
    expect(s.best).toBeLessThan(1.5)
  })

  it('fills a batch by the kriging believer: the fantasy is the posterior mean, the surrogate conditioned on it', () => {
    const kernel = { lengthScales: [0.15], kernelScale: 20, noise: 1e-6 }
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 101, kernel, batch: { size: 3 } })
    const [s0, s1] = Array.from(iterate(alg, { maxSteps: 1, seed: 0 }), (x) => x.state) as BayesianOptimisationState[]
    const batch = s0?.batch ?? []
    expect(batch).toHaveLength(3)
    expect(new Set(s0?.batchIndices).size).toBe(3)
    expect(s0?.next).toEqual(batch[0])
    expect(s0?.fantasies?.[0]).toBeCloseTo(s0?.mean[s0.batchIndices?.[0] ?? 0] ?? 0, 10)
    // The second pick maximises expected improvement under the surrogate conditioned on the first point's fantasy.
    const xs = [...(s0?.x ?? []), batch[0] as number[]]
    const ys = [...(s0?.y ?? []), s0?.fantasies?.[0] as number]
    const p = gpSurrogate(xs, ys, kernel).predict(s0?.grid ?? [])
    const ei = toFlat(expectedImprovement(asTensor(p.mean), asTensor(p.std), Math.min(...ys)))
    const second = s0?.batchAcquisition?.[1] ?? []
    expect(second.map((v, i) => Math.abs(v - (ei[i] ?? 0))).every((d) => d < 1e-9)).toBe(true)
    // A step evaluates the whole batch.
    expect(s1?.evaluations).toBe(7)
    expect(s1?.x.slice(4)).toEqual(batch)
  })

  it('conditions a fitted surrogate on fantasies as a zero-mean process in the units of the objective', () => {
    // What the batch strategies rely on: the fitted posterior is gpSurrogate with the scale and noise times the variance
    // the fit standardised by, and its mean added back.
    const x = [[0.1], [0.3], [0.45], [0.8], [0.95]]
    const y = x.map((p) => forrester(p))
    const fitted = fitGpSurrogate(x, y)
    const mu = y.reduce((a, b) => a + b, 0) / y.length
    const v = varianceOf(y)
    const h = fitted.hyper
    const same = gpSurrogate(
      x,
      y.map((value) => value - mu),
      { lengthScales: h.lengthScales, kernelScale: h.kernelScale * v, noise: h.noise * v },
    )
    const at = [[0.2], [0.6], [0.77]]
    const a = fitted.predict(at)
    const b = same.predict(at)
    for (const [i, m] of a.mean.entries()) {
      expect((b.mean[i] ?? 0) + mu).toBeCloseTo(m, 8)
      expect(b.std[i] ?? 0).toBeCloseTo(a.std[i] ?? 0, 8)
    }
  })

  it('fills a batch by a constant liar, or by independent posterior draws', () => {
    const liar = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: 4,
        grid: 51,
        batch: { size: 3, strategy: 'constant-liar-min' },
      }),
      0,
    )
    expect(liar.fantasies).toEqual([Math.min(...liar.y), Math.min(...liar.y)])
    const thompson = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: 4,
        grid: 51,
        acquisition: 'thompson',
        batch: { size: 3 },
      }),
      0,
    )
    expect(thompson.batch).toHaveLength(3)
    expect(thompson.fantasies).toEqual([])
    expect(() => bayesianOptimisationAlgorithm(forrester, unit, { batch: { size: 2, strategy: 'thompson' } })).toThrow()
  })

  it('refuses a malformed box and Thompson sampling off the grid', () => {
    expect(() => bayesianOptimisationAlgorithm(forrester, { lo: [1], hi: [0] })).toThrow()
    expect(() =>
      bayesianOptimisationAlgorithm(forrester, unit, { acquisition: 'thompson', search: 'lbfgsb' }),
    ).toThrow()
    expect(() => bayesianOptimisationAlgorithm(forrester, unit, { acquisition: 'thompson', grid: 3000 })).toThrow()
  })
})
