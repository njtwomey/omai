import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { smoothSolverConfig } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { asTensor, type Tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { metricSeries, runAlgorithm } from '../trace/index.ts'
import {
  obliquePredict,
  obliqueProbabilities,
  obliqueTreeClassifier,
  softTreeAlgorithm,
  softTreeClassifier,
  softTreeProblem,
  softTreeRegressor,
} from './index.ts'

const x = [
  [0, 0],
  [2, 0],
  [0, 2],
  [1, 1.5],
  [1.5, 1],
  [3, 3],
  [4, 1],
  [1, 4],
  [3.5, 2],
  [2, 3.5],
]
const y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
const maxAbs = (a: ArrayLike<number>): number => Array.from(a).reduce((m, v) => Math.max(m, Math.abs(v)), 0)

// The exclusive-or of the signs of two coordinates: no first split has a gain of its own.
const cloud = toArray(normal(key(3), [100, 2])) as number[][]
const xor = { x: cloud, y: cloud.map(([a, b]) => ((a as number) > 0 !== (b as number) > 0 ? 1 : 0)) }

describe('the soft tree as a function', () => {
  const fitted = softTreeClassifier({ depth: 2 }).fit(xor)

  it('has leaf reach probabilities that sum to one at every temperature, and gates strictly between 0 and 1 when soft', () => {
    for (const temperature of [0.05, 1, 5]) {
      const reach = toArray(fitted.reach(xor.x, temperature)) as number[][]
      expect(reach[0]).toHaveLength(4)
      expect(maxAbs(reach.map((row) => row.reduce((a, b) => a + b, 0) - 1))).toBeLessThan(1e-12)
      const gates = toFlat(fitted.gates(xor.x, temperature))
      expect(Math.min(...gates)).toBeGreaterThanOrEqual(0)
      expect(Math.max(...gates)).toBeLessThanOrEqual(1)
    }
    const hard = toFlat(fitted.gates(xor.x, 0))
    expect(hard.every((g) => g === 0 || g === 1)).toBe(true)
  })

  it('has the reach of a depth-1 tree equal to one minus the gate and the gate', () => {
    const stump = softTreeClassifier({ depth: 1 }).fit({ x, y })
    const reach = toArray(stump.reach(x)) as number[][]
    const gates = toFlat(stump.gates(x))
    reach.forEach((row, i) => {
      expect(row[0]).toBeCloseTo(1 - (gates[i] as number), 12)
      expect(row[1]).toBeCloseTo(gates[i] as number, 12)
    })
  })

  it('hardens to the oblique tree whose predictions are its own at temperature 0', () => {
    const tree = fitted.harden()
    expect(tree.left.slice(0, 3)).toEqual([1, 3, 5])
    expect(tree.right.slice(0, 3)).toEqual([2, 4, 6])
    expect(tree.left.slice(3)).toEqual([-1, -1, -1, -1])
    expect(toFlat(fitted.predict(xor.x, 0))).toEqual(toFlat(obliquePredict(tree, xor.x)))
    const own = toArray(fitted.predictProba?.(xor.x, 0) ?? asTensor([])) as number[][]
    const theirs = toArray(obliqueProbabilities(tree, xor.x)) as number[][]
    expect(maxAbs(own.flatMap((row, i) => row.map((v, k) => v - ((theirs[i] as number[])[k] as number))))).toBeLessThan(
      1e-12,
    )
  })

  it('has its probabilities approach the hard tree as the temperature falls', () => {
    const soft = toArray(fitted.predictProba?.(xor.x, 1e-5) ?? asTensor([])) as number[][]
    const hard = toArray(fitted.predictProba?.(xor.x, 0) ?? asTensor([])) as number[][]
    expect(maxAbs(soft.flatMap((row, i) => row.map((v, k) => v - ((hard[i] as number[])[k] as number))))).toBeLessThan(
      1e-3,
    )
  })
})

describe('the soft tree as a fit', () => {
  it('solves the exclusive-or that a greedy oblique tree of the same depth does not', () => {
    const greedy = obliqueTreeClassifier({ maxDepth: 2 }).fit(xor).score?.(xor) ?? 0
    const soft = softTreeClassifier({ depth: 2, temperature: 0.2 }).fit(xor).score?.(xor) ?? 0
    expect(soft).toBeGreaterThan(0.95)
    expect(soft).toBeGreaterThan(greedy + 0.05)
  })

  it('has an autodiff gradient that agrees with differences, and a loss that never rises along the run', () => {
    const options = {
      classifier: true,
      depth: 2,
      temperature: 0.25,
      ridge: 1e-3,
      init: 'oblique' as const,
      maxIterations: 40,
      tol: 1e-9,
    }
    const problem = softTreeProblem(xor, options, key(0))
    const f = (theta: Value): Value => problem.objective(theta as never) as Value
    const x0 = Array.from(problem.x0 as number[])
    const g = toFlat(grad(f)(asTensor(x0)) as Tensor)
    const value = (v: number[]): number => toFlat(f(asTensor(v)))[0] as number
    for (const i of [0, 5, 7, 12, 16]) {
      const up = x0.map((v, j) => (j === i ? v + 1e-6 : v))
      const down = x0.map((v, j) => (j === i ? v - 1e-6 : v))
      expect(((value(up) - value(down)) / 2e-6 - (g[i] as number)) ** 2).toBeLessThan(1e-12)
    }
    const series = metricSeries(
      softTreeClassifier({ depth: 2, maxIterations: 40, tol: 1e-9 })
        .withObservables({ fit: { 'solver/objective': true } })
        .fit(xor).run,
      'solver/objective',
    ).values
    expect(series.length).toBeGreaterThan(5)
    series.slice(1).forEach((v, i) => {
      expect(v).toBeLessThanOrEqual((series[i] as number) + 1e-9)
    })
    expect(series.at(-1) as number).toBeLessThan((series[0] as number) - 0.05)
  })

  it('reaches the same loss with another solver of the slot', () => {
    const lbfgs = softTreeClassifier({ depth: 1 }).fit({ x, y })
    const bfgs = softTreeClassifier({ depth: 1, solver: smoothSolverConfig({ kind: 'bfgs', gradTol: 1e-6 }) }).fit({
      x,
      y,
    })
    expect(Math.abs(lbfgs.params.objective - bfgs.params.objective)).toBeLessThan(1e-4)
  })

  it('cools through a schedule, ending at its last temperature', () => {
    const fitted = softTreeClassifier({ depth: 2, temperature: [2, 0.5, 0.1], init: 'random' }).fit(xor)
    expect(fitted.params.temperature).toBe(0.1)
    expect(fitted.score?.(xor)).toBeGreaterThan(0.85)
  })

  it('steps through every stage of a schedule in one session, the stage in its state', () => {
    // P3-D5: the stages before the last were run outside the session, which held the last stage only.
    const estimator = softTreeClassifier({ depth: 2, temperature: [2, 0.5, 0.1], init: 'random', maxIterations: 30 })
    const session = estimator.session(xor)
    const first = session.advance({ steps: 1 })
    expect(first.state.stage).toBe(0)
    const last = session.advance()
    expect(last.state.stage).toBe(2)
    expect(session.t).toBeGreaterThan(last.state.stageStep ?? 0)
    const fitted = estimator.fit(xor)
    expect(session.fittedAt(session.t).params.objective).toBeCloseTo(fitted.params.objective, 10)
  })

  it('logs the gates and leaves as tensors of the right shape', () => {
    const algorithm = softTreeAlgorithm(
      xor,
      { classifier: true, depth: 2, temperature: 0.25, ridge: 1e-3, init: 'oblique', maxIterations: 5, tol: 1e-9 },
      key(0),
    )
    const state = runAlgorithm(algorithm, { maxSteps: 2, key: key(0) }).state
    const seen = algorithm.observe?.(state, 2)
    expect(seen?.tensors?.['gates']?.shape).toEqual([3, 3])
    expect(seen?.tensors?.['leaves']?.shape).toEqual([4, 2])
  })
})

describe('the soft tree regressor', () => {
  it('recovers a step function and agrees with its hardened tree at temperature 0', () => {
    const fitted = softTreeRegressor({ depth: 1, ridge: 1e-6 }).fit({ x, y: y.map((v) => 5 * v) })
    const near = Array.from(
      toFlat(
        fitted.predict([
          [0.5, 0.5],
          [3, 3],
        ]),
      ),
    )
    // Soft gates mix a little of the other leaf into each row, so the fitted means overshoot slightly.
    expect(Math.abs(near[0] as number)).toBeLessThan(0.3)
    expect(Math.abs((near[1] as number) - 5)).toBeLessThan(0.3)
    expect(toFlat(fitted.predict(x, 0))).toEqual(toFlat(obliquePredict(fitted.harden(), x)))
    expect(fitted.score?.({ x, y: y.map((v) => 5 * v) })).toBeGreaterThan(0.99)
  })

  it('fits a ramp better with depth 3 than with depth 1', () => {
    const line = {
      x: toArray(asTensor(Array.from({ length: 40 }, (_, i) => [i / 10]))) as number[][],
      y: Array.from({ length: 40 }, (_, i) => i / 10),
    }
    const shallow = softTreeRegressor({ depth: 1 }).fit(line).score?.(line) ?? 0
    const deep = softTreeRegressor({ depth: 3 }).fit(line).score?.(line) ?? 0
    expect(deep).toBeGreaterThan(shallow)
    expect(deep).toBeGreaterThan(0.98)
  })
})

describe('the soft tree checks and keeps its fit', () => {
  it('refuses a depth outside 1 to 10, a non-positive temperature and missing values', () => {
    expect(() => softTreeClassifier({ depth: 0 }).fit({ x, y })).toThrow(/depth/)
    expect(() => softTreeClassifier({ temperature: 0 }).fit({ x, y })).toThrow(/temperature/)
    expect(() => softTreeClassifier({ temperature: [1, -1] }).fit({ x, y })).toThrow(/temperature/)
    expect(() => softTreeClassifier().fit({ x: [[0], [Number.NaN], [1], [2]], y: [0, 1, 0, 1] })).toThrow(/missing/)
  })

  it('keeps its parameters through JSON', () => {
    const fitted = softTreeClassifier({ depth: 1 }).fit({ x, y })
    const revived = softTreeClassifier({ depth: 1 }).revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.predict(x))).toEqual(toFlat(fitted.predict(x)))
  })

  it('starts from the root hyperplane and threshold of the greedy oblique tree of the same depth', () => {
    const greedy = obliqueTreeClassifier({ maxDepth: 2 }).fit(xor).params
    const options = {
      classifier: true,
      depth: 2,
      temperature: 0.25,
      ridge: 1e-3,
      init: 'oblique' as const,
      maxIterations: 5,
      tol: 1e-6,
    }
    const start = softTreeProblem(xor, options, key(0)).x0 as number[]
    // Layout: three gate directions (rows of two), three thresholds, then four leaves of two logits.
    expect(start).toHaveLength(3 * 2 + 3 + 4 * 2)
    expect(start.slice(0, 2)).toEqual(greedy.direction[0])
    expect(start[6]).toBe(greedy.threshold[0])
  })
})
