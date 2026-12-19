import { describe, expect, it } from 'vitest'
import { solve } from '../numerics/linalg/index.ts'
import { flatObjective, smoothSolverConfig } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  div,
  eye,
  matmul,
  mul,
  oneHot,
  repeat,
  reshape,
  sliceAxis,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { mixedModel } from './mixed.ts'
import { multiTaskRidge, multiTaskRidgePath, multiTaskRidgeProblem, taskData } from './multi-task-ridge.ts'

const T = 3
const m = 8
const d = 2
const n = T * m
const x = normal(key(1), [n, d])
const task = cast(repeat(arange(T), m), 'int32')
const slopes = tensor([
  [1, 0.5],
  [1.5, 0.4],
  [0.5, 0.7],
])
const y = add(sum(mul(x, take(slopes, task, 0)), -1), mul(normal(key(2), [n]), 0.2))
const intercepts = take(tensor([2, -1, 0.5]), task, 0)
const yShifted = add(y, intercepts)
const data = taskData(x, y, task)
const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 8): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}

/** The penalty-1 ridge regression on the augmented design (the stand-in's route), by its normal equations. */
function augmentedRidge(xs: Value, ys: Value, l1: number, l2: number): { shared: number[]; deviations: number[][] } {
  const member = oneHot(task, T)
  const own = reshape(mul(reshape(xs, [n, 1, d]), reshape(member, [n, T, 1])), [n, T * d])
  const z = concat([div(xs, Math.sqrt(l2)), div(own, Math.sqrt(l1))], 1)
  const lhs = add(matmul(transpose(z), z), eye((T + 1) * d))
  const u = flat(solve(lhs, matmul(transpose(z), reshape(ys, [n, 1]))))
  return {
    shared: u.slice(0, d).map((v) => v / Math.sqrt(l2)),
    deviations: Array.from({ length: T }, (_, t) => u.slice((1 + t) * d, (2 + t) * d).map((v) => v / Math.sqrt(l1))),
  }
}

/** Each task's rows centred on the task's own means. */
function centredByTask(v: Value): Value {
  const member = oneHot(task, T)
  const counts = reshape(sum(member, 0), [T, 1])
  const rows = v.shape.length === 1 ? reshape(v, [n, 1]) : v
  const means = div(matmul(transpose(member), rows), counts)
  const centred = sub(rows, matmul(member, means))
  return v.shape.length === 1 ? reshape(centred, [n]) : centred
}

describe('multiTaskRidge', () => {
  it('matches the ridge regression on the augmented design (no intercept)', () => {
    const fit = multiTaskRidge({ lambdaTask: 2, lambdaShared: 0.5, fitIntercept: false }).fit(data)
    const oracle = augmentedRidge(x, y, 2, 0.5)
    close(fit.params.shared, oracle.shared)
    for (const [t, row] of oracle.deviations.entries()) close(fit.params.deviations[t] ?? [], row)
    for (const [t, row] of fit.params.coef.entries()) {
      close(
        row,
        (fit.params.shared ?? []).map((w, j) => w + (fit.params.deviations[t]?.[j] ?? 0)),
        12,
      )
    }
  })

  it('centres each task for its own intercept, which is the task mean of the targets less the fitted slope part', () => {
    const fit = multiTaskRidge({ lambdaTask: 2, lambdaShared: 0.5 }).fit(taskData(x, yShifted, task))
    const oracle = augmentedRidge(centredByTask(x), centredByTask(yShifted), 2, 0.5)
    close(fit.params.shared, oracle.shared)
    // The residuals of every task sum to zero: the intercept is unpenalised.
    const fitted = fit.predict(x, task)
    const residual = sub(yShifted, fitted)
    close(flat(sum(mul(oneHot(task, T), reshape(residual, [n, 1])), 0)), [0, 0, 0], 10)
  })

  it('pools the tasks as lambdaTask grows and fits them apart as it falls', () => {
    const member = oneHot(task, T)
    const xc = centredByTask(x)
    const yc = centredByTask(y)
    // Pooled ridge on the centred data with penalty lambdaShared.
    const pooled = flat(
      solve(add(matmul(transpose(xc), xc), mul(eye(d), 0.3)), matmul(transpose(xc), reshape(yc, [n, 1]))),
    )
    const pooledFit = multiTaskRidge({ lambdaTask: 1e7, lambdaShared: 0.3 }).fit(data)
    for (const row of pooledFit.params.coef) close(row, pooled, 4)
    // Each task alone with ridge penalty lambdaTask once the shared part is crushed.
    const apart = multiTaskRidge({ lambdaTask: 0.7, lambdaShared: 1e9 }).fit(data)
    for (let t = 0; t < T; t++) {
      const rows = Array.from({ length: m }, (_, i) => t * m + i)
      const xt = take(xc, rows, 0)
      const yt = take(yc, rows, 0)
      const alone = flat(
        solve(add(matmul(transpose(xt), xt), mul(eye(d), 0.7)), matmul(transpose(xt), reshape(yt, [m, 1]))),
      )
      close(apart.params.coef[t] ?? [], alone, 5)
    }
    expect(member.shape).toEqual([n, T])
  })

  it('reaches the same coefficients with Newton, L-BFGS and conjugate gradients as with the closed form', () => {
    const base = { lambdaTask: 1.5, lambdaShared: 0.2 }
    const closed = multiTaskRidge(base).fit(data)
    const solvers = [
      { solver: { kind: 'newton' }, digits: 9 },
      { solver: { kind: 'lbfgs', ftol: 1e-15 }, digits: 4 },
      { solver: { kind: 'conjugateGradient' }, digits: 4 },
    ] as const
    for (const { solver, digits } of solvers) {
      const other = multiTaskRidge({
        ...base,
        solver: smoothSolverConfig({ ...solver, gradTol: 1e-10 }),
        maxIterations: 2000,
      }).fit(data)
      for (const [t, row] of closed.params.coef.entries()) close(other.params.coef[t] ?? [], row, digits)
    }
  })

  it('is the stationary point of its smooth problem, which is the written-out objective', () => {
    const l1 = 1.5
    const l2 = 0.2
    const problem = multiTaskRidgeProblem(data, { lambdaTask: l1, lambdaShared: l2, fitIntercept: false })
    const fit = multiTaskRidge({ lambdaTask: l1, lambdaShared: l2, fitIntercept: false }).fit(data)
    const theta = [...fit.params.shared, ...fit.params.deviations.flat()]
    const at = flatObjective(problem.objective, problem.x0)
    expect(Math.max(...Array.from(at.valueAndGrad(theta).grad).map(Math.abs))).toBeLessThan(1e-9)
    // The objective at theta, written out: half the squared errors plus the half penalties.
    const w = toArray(add(tensor(fit.params.deviations), tensor(fit.params.shared))) as number[][]
    const errors = flat(sub(y, sum(mul(x, take(tensor(w), task, 0)), -1)))
    const expected =
      0.5 * errors.reduce((s, e) => s + e * e, 0) +
      0.5 * l1 * fit.params.deviations.flat().reduce((s, v) => s + v * v, 0) +
      0.5 * l2 * fit.params.shared.reduce((s, v) => s + v * v, 0)
    expect(at.valueAndGrad(theta).value).toBeCloseTo(expected, 9)
    // It is not stationary at the start.
    expect(Math.max(...Array.from(at.valueAndGrad(problem.x0 as number[]).grad).map(Math.abs))).toBeGreaterThan(0.1)
  })

  it('reproduces the best linear unbiased predictions of the random-slope mixed model', () => {
    // One feature, no intercepts; lambdaTask = sigma^2 / psi from the REML fit, the shared slope left nearly unpenalised.
    const x1 = sliceAxis(x, 1, 0, 1)
    const rows = toArray(concat([reshape(cast(task, 'float64'), [n, 1]), x1], 1)) as number[][]
    const reml = mixedModel({ fitIntercept: false, randomIntercept: false, randomSlopes: [0] }).fit({
      x: rows,
      y: flat(y),
    })
    const { sigma2, randomCovariance, coef, randomEffects } = reml.params
    const psi = randomCovariance[0]?.[0] ?? 1
    const fit = multiTaskRidge({ lambdaTask: sigma2 / psi, lambdaShared: 1e-9, fitIntercept: false }).fit(
      taskData(x1, y, task),
    )
    close(
      fit.params.coef.map((row) => row[0] ?? 0),
      randomEffects.map((b) => (coef[0] ?? 0) + (b[0] ?? 0)),
      5,
    )
  })

  it('predicts with the task coefficients, the shared ones, and refuses tasks it has not seen', () => {
    const fit = multiTaskRidge({ lambdaTask: 1, lambdaShared: 0.1 }).fit(taskData(x, yShifted, task))
    const row = [[0.3, -0.2]]
    const w1 = fit.params.coef[1] ?? []
    const expected = (w1[0] ?? 0) * 0.3 + (w1[1] ?? 0) * -0.2 + (fit.params.intercepts[1] ?? 0)
    close(flat(fit.predict(row, [1])), [expected], 12)
    close(flat(fit.predict(row, 1)), [expected], 12)
    const shared = (fit.params.shared[0] ?? 0) * 0.3 + (fit.params.shared[1] ?? 0) * -0.2 + fit.params.sharedIntercept
    close(flat(fit.predict(row)), [shared], 12)
    expect(fit.params.sharedIntercept).toBeCloseTo(fit.params.intercepts.reduce((s, v) => s + v, 0) / T, 12)
    expect(() => fit.predict(row, [7])).toThrow(/task 7 was not seen/)
    expect(() => fit.predict([[1, 2, 3]], [0])).toThrow(/features/)
    expect(fit.score(taskData(x, yShifted, task))).toBeGreaterThan(0.9)
  })

  it('refuses non-positive penalties, weights, and data without targets or tasks', () => {
    expect(() => multiTaskRidge({ lambdaTask: 0 }).fit(data)).toThrow(/positive/)
    expect(() => multiTaskRidge({ lambdaShared: -1 }).fit(data)).toThrow(/positive/)
    expect(() => multiTaskRidge().fit({ x, y })).toThrow(/task of every row/)
    expect(() => multiTaskRidge().fit({ x, task } as never)).toThrow(/targets/)
    expect(() => multiTaskRidge().fit({ ...data, weights: flat(y) })).toThrow(/weights/)
    expect(() => multiTaskRidge().fit(taskData(x, y, [0, 1]))).toThrow(/task labels/)
  })

  it('revives from its parameters', () => {
    const estimator = multiTaskRidge({ lambdaTask: 0.5 })
    const fit = estimator.fit(data)
    const again = estimator.revive(JSON.parse(JSON.stringify(fit.params)))
    close(flat(again.predict(x, task)), flat(fit.predict(x, task)), 12)
  })
})

describe('multiTaskRidgePath', () => {
  const lambdasTask = [1e-6, 0.1, 1, 10, 1e6]
  const path = multiTaskRidgePath(data, { lambdasTask, lambdaShared: 0.3 })

  it('has the fit of the estimator at every penalty', () => {
    for (const [l, lambda] of lambdasTask.entries()) {
      const fit = multiTaskRidge({ lambdaTask: lambda, lambdaShared: 0.3 }).fit(data)
      for (const [t, row] of fit.params.coef.entries()) close(path.coef[l]?.[t] ?? [], row, 9)
      close(path.intercepts[l] ?? [], fit.params.intercepts, 9)
    }
  })

  it('shrinks the deviations as the task penalty grows, from separate fits to one pooled fit', () => {
    const sizes = path.deviations.map((rows) => rows.flat().reduce((s, v) => s + v * v, 0))
    for (let i = 1; i < sizes.length; i++) expect(sizes[i] ?? 0).toBeLessThan(sizes[i - 1] ?? 0)
    expect(sizes[sizes.length - 1] ?? 1).toBeLessThan(1e-10)
    // At the large end every task has the same coefficients, the shared ones.
    for (const row of path.coef[lambdasTask.length - 1] ?? []) close(row, path.shared[lambdasTask.length - 1] ?? [], 4)
    expect(path.tasks).toEqual([0, 1, 2])
  })
})
