import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { linearModel } from '../linear/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { flatObjective, loggedSolver, newtonAt, type SolverReached } from '../optim/index.ts'
import { foldIn, key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  type PreferenceModel,
  preferencePrior,
  preferenceProblem,
  preferenceRewardModel,
  selectQuery,
} from './preference-reward.ts'

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z))
const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((acc, x, i) => acc + x * (b[i] ?? 0), 0)

/** Seeded answers of a rater with reward weights theta to pairs of differences: 1 when the first segment wins. */
function answers(theta: readonly number[], n: number, seed: number): { differences: number[][]; preferred: number[] } {
  const raw = toFlat(uniform(key(seed), [n * theta.length]))
  const draws = toFlat(uniform(foldIn(key(seed), 1), [n]))
  const differences = Array.from({ length: n }, (_, i) => theta.map((_, j) => 4 * (raw[i * theta.length + j] ?? 0) - 2))
  const preferred = differences.map((d, i) => ((draws[i] ?? 1) < sigmoid(dot(theta, d)) ? 1 : 0))
  return { differences, preferred }
}

describe('preferenceRewardModel', () => {
  it('has the log-odds of the answers as its weight when every pair has the same difference (alpha = 0)', () => {
    // Three of four answers prefer the first segment: sigmoid(w) = 3/4, so w = log 3.
    const model = preferenceRewardModel({ alpha: 0 }).fit({ x: [[1], [1], [1], [1]], y: [1, 1, 1, 0] })
    expect(model.weights[0]).toBeCloseTo(Math.log(3), 8)
    expect(model.probability([1])).toBeCloseTo(0.75, 8)
  })

  it('solves the ridge condition sigmoid(w) - k/n + alpha w = 0 in one dimension', () => {
    const alpha = 0.3
    const model = preferenceRewardModel({ alpha }).fit({ x: [[1], [1], [1], [1], [1]], y: [1, 1, 0, 0, 0] })
    const w = model.weights[0] ?? 0
    expect(sigmoid(w) - 2 / 5 + alpha * w).toBeCloseTo(0, 9)
  })

  it('has zero gradient at the fit, and a larger objective at nearby weights', () => {
    const { differences, preferred } = answers([1.5, -1, 0.5], 400, 3)
    const alpha = 0.01
    const model = preferenceRewardModel({ alpha }).fit({ x: differences, y: preferred })
    const flat = flatObjective(preferenceProblem(differences, preferred, alpha).objective, [0, 0, 0])
    const f = (w: readonly number[]): number => flat.value(w)
    const g = flat.valueAndGrad(model.weights).grad
    expect(Math.max(...Array.from(g, Math.abs))).toBeLessThan(1e-8)
    for (const shift of [
      [0.05, 0, 0],
      [0, -0.05, 0],
      [0, 0, 0.05],
    ]) {
      expect(f(model.weights.map((w, i) => w + (shift[i] ?? 0)))).toBeGreaterThan(f(model.weights))
    }
  })

  it('has a gradient and a Hessian that match central differences of the value and of the gradient', () => {
    const { differences, preferred } = answers([1, -0.5], 50, 2)
    const flat = flatObjective(preferenceProblem(differences, preferred, 0.1).objective, [0, 0])
    const w = [0.4, -0.7]
    const h = 1e-6
    const hessian = flat.hessian(w)
    for (const i of [0, 1]) {
      const up = w.map((x, k) => (k === i ? x + h : x))
      const down = w.map((x, k) => (k === i ? x - h : x))
      expect(flat.valueAndGrad(w).grad[i]).toBeCloseTo((flat.value(up) - flat.value(down)) / (2 * h), 6)
      for (const j of [0, 1]) {
        const gu = flat.valueAndGrad(up).grad[j] ?? 0
        const gd = flat.valueAndGrad(down).grad[j] ?? 0
        expect(hessian[j * 2 + i]).toBeCloseTo((gu - gd) / (2 * h), 5)
      }
    }
  })

  it('agrees with the L-BFGS solver of the slot and with linearModel (binomial, no intercept)', () => {
    const { differences, preferred } = answers([1, -2], 300, 5)
    const alpha = 0.05
    const newton = preferenceRewardModel({ alpha }).fit({ x: differences, y: preferred })
    const lbfgs = preferenceRewardModel({ alpha, solver: { kind: 'lbfgs' } as never }).fit({
      x: differences,
      y: preferred,
    })
    const glm = linearModel({ family: 'binomial', fitIntercept: false, alpha }).fit({ x: differences, y: preferred })
    for (const [i, w] of newton.weights.entries()) {
      expect(lbfgs.weights[i]).toBeCloseTo(w, 4)
      expect(glm.params.coef[i]).toBeCloseTo(w, 5)
    }
  })

  it('recovers the weights of a simulated rater from enough answers', () => {
    const theta = [1.5, -1, 0.5]
    const { differences, preferred } = answers(theta, 4000, 7)
    const model = preferenceRewardModel({ alpha: 1e-4 }).fit({ x: differences, y: preferred })
    expect(Math.max(...theta.map((t, i) => Math.abs(t - (model.weights[i] ?? 0))))).toBeLessThan(0.2)
  })

  it('gives finite weights when every answer agrees (the ridge), and zero weights before any answer', () => {
    const model = preferenceRewardModel().fit({
      x: [
        [1, 0],
        [2, 1],
      ],
      y: [1, 1],
    })
    expect(model.weights.every(Number.isFinite)).toBe(true)
    expect(model.weights[0]).toBeGreaterThan(0)
    expect(preferencePrior(3).weights).toEqual([0, 0, 0])
    expect(preferencePrior(3).probability([1, 2, 3])).toBe(0.5)
  })

  it('is antisymmetric: the probabilities of the two orders of a pair add to 1 (property)', () => {
    const model = preferenceRewardModel().fit({
      x: [
        [1, 2],
        [-1, 0.5],
        [0.3, -2],
      ],
      y: [1, 0, 1],
    })
    fc.assert(
      fc.property(fc.double({ min: -5, max: 5, noNaN: true }), fc.double({ min: -5, max: 5, noNaN: true }), (a, b) => {
        expect(model.probability([a, b]) + model.probability([-a, -b])).toBeCloseTo(1, 12)
      }),
    )
    expect(model.reward([1, 1])).toBeCloseTo((model.weights[0] ?? 0) + (model.weights[1] ?? 0), 12)
  })

  it('rejects empty or mismatched data and a negative penalty', () => {
    expect(() => preferenceRewardModel().fit({ x: [], y: [] })).toThrow(/at least one/)
    expect(() => preferenceRewardModel().fit({ x: [[1]], y: [1, 0] })).toThrow(/one preference per difference/)
    expect(() => preferenceRewardModel({ alpha: -1 })).toThrow(/non-negative/)
  })

  it('is minimised by the solver slot to the same point from the problem alone (the objective is the model)', () => {
    const { differences, preferred } = answers([0.8, 0.4], 120, 11)
    const problem = preferenceProblem(differences, preferred, 0.02)
    const run = runAlgorithm(loggedSolver(problem, newtonAt(1e-11), key(0)), { maxSteps: 100 })
    const model = preferenceRewardModel({ alpha: 0.02 }).fit({ x: differences, y: preferred })
    for (const [i, w] of model.weights.entries()) expect((run.state as SolverReached).x[i]).toBeCloseTo(w, 8)
  })
})

describe('selectQuery', () => {
  const answered = [
    [3, 0],
    [-3, 0],
    [2, 0],
    [-2, 0],
  ]
  const model = preferenceRewardModel().fit({ x: answered, y: [1, 0, 1, 0] })

  it('chooses the pair whose probability is nearest a half under uncertainty sampling', () => {
    // The model's weight on the first feature is positive, so a small first-feature difference is the toss-up.
    const candidates = [
      [3, 0],
      [0.1, 0],
      [-2, 0],
    ]
    expect(selectQuery(model, candidates, answered, 'uncertainty')).toBe(1)
  })

  it('chooses the direction the answers say nothing about under the information rule, though the probabilities are equal', () => {
    // The model has no weight on the second feature, so both candidates give the same probability, but only the second
    // direction is unexplored by the answers.
    const candidates = [
      [1, 0],
      [0, 1],
    ]
    const p = candidates.map((d) => model.probability(d))
    expect(selectQuery(model, candidates, answered, 'information')).toBe(1)
    expect(p[0]).not.toBeCloseTo(0.5, 3)
  })

  it('maximises the D-optimal score p (1 - p) d A^-1 d with A = I + sum p_i (1 - p_i) d_i d_i (property)', () => {
    const rows = fc.array(fc.array(fc.double({ min: -2, max: 2, noNaN: true }), { minLength: 2, maxLength: 2 }), {
      minLength: 2,
      maxLength: 6,
    })
    const done = [
      [1, 0.5],
      [-0.5, 1],
      [0.3, -1],
    ]
    const m = preferenceRewardModel().fit({ x: done, y: [1, 0, 1] })
    const A = [
      [1, 0],
      [0, 1],
    ]
    for (const d of done) {
      const p = m.probability(d)
      for (const i of [0, 1])
        for (const j of [0, 1]) (A[i] as number[])[j] = (A[i]?.[j] ?? 0) + p * (1 - p) * (d[i] ?? 0) * (d[j] ?? 0)
    }
    fc.assert(
      fc.property(rows, (candidates) => {
        const score = candidates.map((d) => {
          const p = m.probability(d)
          return p * (1 - p) * dot(d, toFlat(solve(A, d)))
        })
        const chosen = selectQuery(m, candidates, done, 'information')
        const live = candidates.map((d, i) => (d.every((x) => x === 0) ? -Infinity : (score[i] ?? 0)))
        expect(live[chosen]).toBeCloseTo(Math.max(...live), 10)
      }),
    )
  })

  it('removes the most volume with the pair the posterior is split on, under the volume rule', () => {
    // The first feature is pinned down by the answers, the second is not: its sign is a toss-up for the posterior.
    const candidates = [
      [2, 0],
      [0, 2],
    ]
    expect(selectQuery(model, candidates, answered, 'volume', { samples: 400, key: key(3) })).toBe(1)
  })

  it('never asks about a pair of identical segments, and throws without candidates', () => {
    const candidates = [
      [0, 0],
      [1, 1],
    ]
    for (const rule of ['uncertainty', 'information', 'volume'] as const) {
      expect(selectQuery(model, candidates, answered, rule)).toBe(1)
    }
    expect(() => selectQuery(model, [], answered, 'uncertainty')).toThrow(/no candidates/)
  })

  it('learns the rater faster with informative queries than with random ones', () => {
    const theta = [2, -1, 0.5]
    let informativeError = 0
    let randomError = 0
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      for (const rule of ['information', 'random'] as const) {
        const pool = answers(theta, 150, 100 + seed).differences
        const done: number[][] = []
        const labels: number[] = []
        let current: PreferenceModel = preferencePrior(3, { alpha: 0.05 })
        for (let q = 0; q < 14; q++) {
          const candidates = Array.from({ length: 20 }, (_, i) => pool[(q * 20 + i) % pool.length] as number[])
          const pick = rule === 'information' ? selectQuery(current, candidates, done, 'information') : 0
          const d = candidates[pick] as number[]
          const u = toFlat(uniform(foldIn(key(seed), q), [1]))[0] ?? 1
          done.push(d)
          labels.push(u < sigmoid(dot(theta, d)) ? 1 : 0)
          current = preferenceRewardModel({ alpha: 0.05 }).fit({ x: done, y: labels })
        }
        const err = Math.hypot(...theta.map((t, i) => t - (current.weights[i] ?? 0)))
        if (rule === 'information') informativeError += err
        else randomError += err
      }
    }
    expect(informativeError).toBeLessThan(randomError)
  })
})
