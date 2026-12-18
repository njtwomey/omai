import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { applyTree } from '../trees/tree.ts'
import { extraTreesClassifier, extraTreesRegressor } from './forest.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor, gradientBoostingSurvival } from './gradient-boosting.ts'
import { refitForest, refitForestAlgorithm, refreshBoosting, refreshBoostingAlgorithm } from './refresh.ts'

const code = (f: () => unknown): string | undefined => {
  try {
    f()
  } catch (e) {
    return e instanceof OmaiError ? e.code : 'other'
  }
  return undefined
}

const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i * 1.3), Math.cos(i * 0.7), (i % 7) / 7])
const y = x.map(([a = 0, b = 0, c = 0]) => 2 * a + b * b + 0.5 * c)
const shifted = y.map((v) => 3 * v + 1)
const near = (a: readonly number[], b: readonly number[], tol = 1e-9): void => {
  expect(a).toHaveLength(b.length)
  a.forEach((v, i) => {
    expect(v).toBeCloseTo(b[i] ?? Number.NaN, -Math.log10(tol))
  })
}

describe('refitForest', () => {
  const estimator = extraTreesRegressor({ nEstimators: 6 })
  const fit = estimator.fit({ x, y }, { key: key(0) })

  it('gives a forest grown on every row, without a bootstrap, its own predictions back', () => {
    const same = estimator.revive(refitForest(fit, { x, y }))
    near(toFlat(same.predict(x)), toFlat(fit.predict(x)), 1e-12)
  })

  it('fills each leaf with the mean of the new targets of the rows that fell in it, in each tree', () => {
    const fresh = estimator.revive(refitForest(fit, { x, y: shifted }))
    const train = toArray(fit.apply(x)) as number[][]
    const query = x.slice(3, 11)
    const at = toArray(fit.apply(query)) as number[][]
    const expected = query.map((_, q) => {
      let total = 0
      for (let t = 0; t < 6; t++) {
        const leaf = at[q]?.[t]
        const members = train.flatMap((row, i) => (row[t] === leaf ? [shifted[i] ?? 0] : []))
        total += members.reduce((a, b) => a + b, 0) / members.length
      }
      return total / 6
    })
    near(toFlat(fresh.predict(query)), expected, 1e-10)
  })

  it('keeps every split, counts each new row once in every tree and drops the out-of-bag score', () => {
    const params = refitForest(fit, { x, y: shifted })
    params.trees.forEach((tree, t) => {
      expect(tree.feature).toEqual(fit.params.trees[t]?.feature)
      expect(tree.threshold).toEqual(fit.params.trees[t]?.threshold)
    })
    expect(params.bags.every((bag) => bag.length === 40 && bag.every((c) => c === 1))).toBe(true)
    expect(params.oobScore).toBeNull()
  })

  it('swaps the class proportions of a classifier fitted to the labels the other way round', () => {
    const labels = x.map(([a = 0]) => (a > 0 ? 1 : 0))
    const classifier = extraTreesClassifier({ nEstimators: 5 })
    const forest = classifier.fit({ x, y: labels }, { key: key(1) })
    const flipped = classifier.revive(refitForest(forest, { x, y: labels.map((l) => 1 - l) }))
    const before = toArray(forest.predictProba?.(x) as Tensor) as number[][]
    const after = toArray(flipped.predictProba?.(x) as Tensor) as number[][]
    before.forEach((row, i) => {
      expect(after[i]?.[0]).toBeCloseTo(row[1] ?? Number.NaN, 12)
      expect(after[i]?.[1]).toBeCloseTo(row[0] ?? Number.NaN, 12)
    })
  })

  it('is the same as its algorithm, tree by tree, with the stale error of the trees as they were', () => {
    const params = refitForest(fit, { x, y: shifted })
    const run = runAlgorithm(refitForestAlgorithm(fit, { x, y: shifted }), { maxSteps: 6 })
    expect(run.status).toBe('completed')
    expect(run.state.iteration).toBe(6)
    expect(run.state.trees.map((t) => t.value)).toEqual(params.trees.map((t) => t.value))
    const old = toFlat(fit.predict(x))
    const stale = old.reduce((a, v, i) => a + (v - (shifted[i] ?? 0)) ** 2, 0) / old.length
    expect(run.state.staleError).toBeCloseTo(stale, 10)
    const fresh = toFlat(estimator.revive(params).predict(x))
    expect(run.state.error).toBeCloseTo(
      fresh.reduce((a, v, i) => a + (v - (shifted[i] ?? 0)) ** 2, 0) / fresh.length,
      10,
    )
    expect(run.state.error).toBeLessThan(run.state.staleError)
  })

  it('counts the leaves no new row reaches, and keeps their values', () => {
    const half = x.filter((_, i) => i % 2 === 0)
    const run = runAlgorithm(refitForestAlgorithm(fit, { x: half, y: half.map(([a = 0]) => a) }), { maxSteps: 6 })
    expect(run.state.emptyLeaves).toBeGreaterThanOrEqual(0)
    const tree = run.state.trees[5]
    const old = fit.params.trees[5]
    if (tree === undefined || old === undefined) throw new Error('missing tree')
    tree.left.forEach((l, node) => {
      if (l === -1 && tree.nSamples[node] === 0) expect(tree.value[node]).toEqual(old.value[node])
    })
  })

  it('refuses a missing target and a label the forest has no class for', () => {
    expect(code(() => refitForest(fit, { x }))).toBe('value')
    const classifier = extraTreesClassifier({ nEstimators: 2 }).fit(
      { x, y: x.map(([a = 0]) => (a > 0 ? 1 : 0)) },
      { key: key(0) },
    )
    expect(code(() => refitForest(classifier, { x, y: x.map(() => 5) }))).toBe('value')
  })
})

describe('refreshBoosting', () => {
  const closeEnough = (a: readonly number[], b: readonly number[]): void => near(a, b, 1e-9)

  const regressionConfigs = [
    ['squared error', { loss: 'squared_error' as const }, {}],
    ['absolute error', { loss: 'absolute_error' as const }, {}],
    ['huber', { loss: 'huber' as const, alpha: 0.8 }, { alpha: 0.8 }],
    ['quantile', { loss: 'quantile' as const, alpha: 0.7 }, { alpha: 0.7 }],
    [
      'Newton leaves',
      { loss: 'squared_error' as const, leaves: 'newton' as const, l2: 1 },
      { leaves: 'newton' as const, l2: 1 },
    ],
    ['mean leaves', { loss: 'absolute_error' as const, leaves: 'mean' as const }, { leaves: 'mean' as const }],
  ] as const

  for (const [name, hyper, refresh] of regressionConfigs) {
    it(`comes back as it was on its own rows: ${name}`, () => {
      const estimator = gradientBoostingRegressor({ nEstimators: 6, maxDepth: 2, learningRate: 0.4, ...hyper })
      const model = estimator.fit({ x, y }, { key: key(0) })
      const same = estimator.revive(refreshBoosting(model, { x, y }, refresh))
      closeEnough(toFlat(same.decisionFunction(x)), toFlat(model.decisionFunction(x)))
    })
  }

  it('comes back as it was on its own rows: Poisson', () => {
    const counts = y.map((v) => Math.round(Math.abs(v) * 3))
    const estimator = gradientBoostingRegressor({ nEstimators: 5, maxDepth: 2, learningRate: 0.3, loss: 'poisson' })
    const model = estimator.fit({ x, y: counts }, { key: key(0) })
    const same = estimator.revive(refreshBoosting(model, { x, y: counts }))
    closeEnough(toFlat(same.decisionFunction(x)), toFlat(model.decisionFunction(x)))
  })

  for (const loss of ['log_loss', 'exponential'] as const) {
    it(`comes back as it was on its own rows: a binary classifier with ${loss}`, () => {
      const labels = y.map((v) => (v > 0.5 ? 1 : 0))
      const estimator = gradientBoostingClassifier({ nEstimators: 5, maxDepth: 2, learningRate: 0.4, loss })
      const model = estimator.fit({ x, y: labels }, { key: key(0) })
      const same = estimator.revive(refreshBoosting(model, { x, y: labels }))
      closeEnough(toFlat(same.decisionFunction(x)), toFlat(model.decisionFunction(x)))
    })
  }

  it('comes back as it was on its own rows: three classes', () => {
    const labels = y.map((v) => (v < -0.3 ? 0 : v < 0.9 ? 1 : 2))
    const estimator = gradientBoostingClassifier({ nEstimators: 4, maxDepth: 2, learningRate: 0.5 })
    const model = estimator.fit({ x, y: labels }, { key: key(0) })
    const same = estimator.revive(refreshBoosting(model, { x, y: labels }))
    closeEnough(toFlat(same.decisionFunction(x)), toFlat(model.decisionFunction(x)))
  })

  it('sets each stage by the mean residual of the new rows against the stages refreshed before it', () => {
    const estimator = gradientBoostingRegressor({ nEstimators: 3, maxDepth: 2, learningRate: 0.5 })
    const model = estimator.fit({ x, y }, { key: key(0) })
    const refreshed = refreshBoosting(model, { x, y: shifted })
    expect(refreshed.init).toEqual(model.params.init)
    let f = x.map(() => model.params.init[0] ?? 0)
    refreshed.stages.forEach((stage, m) => {
      const tree = model.params.stages[m]?.[0]
      const after = stage[0]
      if (tree === undefined || after === undefined) throw new Error('missing stage')
      const leaves = Array.from(applyTree(tree, x))
      const residual = f.map((v, i) => (shifted[i] ?? 0) - v)
      for (const leaf of new Set(leaves)) {
        const members = leaves.flatMap((l, i) => (l === leaf ? [residual[i] ?? 0] : []))
        expect(after.value[leaf]?.[0]).toBeCloseTo(members.reduce((a, b) => a + b, 0) / members.length, 12)
      }
      f = f.map((v, i) => v + 0.5 * (after.value[leaves[i] ?? 0]?.[0] ?? 0))
    })
  })

  it('recomputes the constant of the model from the new targets when asked', () => {
    const model = gradientBoostingRegressor({ nEstimators: 2, maxDepth: 1 }).fit({ x, y }, { key: key(0) })
    const kept = refreshBoosting(model, { x, y: shifted })
    const again = refreshBoosting(model, { x, y: shifted }, { init: 'refit' })
    expect(kept.init[0]).toBe(model.params.init[0])
    expect(again.init[0]).toBeCloseTo(shifted.reduce((a, b) => a + b, 0) / shifted.length, 12)
  })

  it('records the loss of each refreshed stage beside the stale one, falling as the stages are refreshed', () => {
    const model = gradientBoostingRegressor({ nEstimators: 8, maxDepth: 2, learningRate: 0.5 }).fit(
      { x, y },
      { key: key(0) },
    )
    const run = runAlgorithm(refreshBoostingAlgorithm(model, { x, y: shifted }), { maxSteps: 8 })
    expect(run.status).toBe('completed')
    expect(run.state.iteration).toBe(8)
    const function_ = refreshBoosting(model, { x, y: shifted })
    expect(run.state.stages.map((s) => s.map((t) => t.value))).toEqual(
      function_.stages.map((s) => s.map((t) => t.value)),
    )
    const old = toFlat(model.predict(x))
    expect(run.state.staleLoss).toBeCloseTo(
      old.reduce((a, v, i) => a + (v - (shifted[i] ?? 0)) ** 2, 0) / old.length,
      9,
    )
    expect(run.state.loss).toBeLessThan(run.state.staleLoss / 10)
  })

  it('counts the leaves no new row reaches and leaves their values as they were', () => {
    const model = gradientBoostingRegressor({ nEstimators: 3, maxDepth: 3, learningRate: 0.5 }).fit(
      { x, y },
      { key: key(0) },
    )
    const part = x.filter(([a = 0]) => a > 0.3)
    const run = runAlgorithm(refreshBoostingAlgorithm(model, { x: part, y: part.map(([a = 0]) => a) }), { maxSteps: 3 })
    expect(run.state.emptyLeaves).toBeGreaterThan(0)
    const [tree, old] = [run.state.stages[2]?.[0], model.params.stages[2]?.[0]]
    if (tree === undefined || old === undefined) throw new Error('missing tree')
    tree.left.forEach((l, node) => {
      if (l === -1 && tree.nSamples[node] === 0) expect(tree.value[node]).toEqual(old.value[node])
    })
  })

  it('refuses a survival loss, Newton leaves under a loss with no hessian, no targets and a label the model has no class for', () => {
    const survival = gradientBoostingSurvival({ nEstimators: 2, maxDepth: 1 }).fit(
      { x, y: x.map((_row, i) => [1 + (i % 5), i % 3 === 0 ? 0 : 1]) },
      { key: key(0) },
    )
    expect(code(() => refreshBoosting(survival, { x, y: x.map((_row, i) => [1 + (i % 5), 1]) }))).toBe('value')
    const model = gradientBoostingRegressor({ nEstimators: 2, maxDepth: 1, loss: 'absolute_error' }).fit(
      { x, y },
      { key: key(0) },
    )
    expect(code(() => refreshBoosting(model, { x, y }, { leaves: 'newton' }))).toBe('value')
    expect(code(() => refreshBoosting(model, { x }))).toBe('value')
    const classifier = gradientBoostingClassifier({ nEstimators: 2, maxDepth: 1 }).fit(
      { x, y: y.map((v) => (v > 0.5 ? 1 : 0)) },
      { key: key(0) },
    )
    expect(code(() => refreshBoosting(classifier, { x, y: y.map(() => 4) }))).toBe('value')
  })
})
