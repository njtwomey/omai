// The decision tree on a planted table (ties, missing values, weights, a category column): what a fit and a growth must satisfy
// whichever criterion or order of growth made them. An unrestricted tree reproduces its training rows, the limits on depth, leaves
// and leaf size hold, every criterion beats the constant, a category column is split by subsets of its codes, a cost-complexity
// penalty is pruning the full tree, and a session or a resumed run does not depend on how it was read or stopped.
import { describe, expect, it } from 'vitest'
import { plantedTable } from '../../testing/supervised.ts'
import { key } from '../random/index.ts'
import {
  arange,
  equal,
  exp,
  mean,
  mod,
  mul,
  sliceAxis,
  square,
  squeeze,
  stack,
  sub,
  type Tensor,
  toFlat,
  variance,
  where,
} from '../tensor/index.ts'
import { iterate, policies, recorder, runAlgorithm, stateToJson } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from './decision-tree.ts'
import { growTreeAlgorithm, splitProblem, treeData } from './grow.ts'
import { pruneTree } from './prune.ts'
import type { FittedTree } from './tree.ts'

const k = key(5)
const table = plantedTable(11, 150, 4, 0.08)
const clean = plantedTable(21, 120, 4)

const scalar = (v: unknown): number => toFlat(v as Tensor)[0] ?? Number.NaN
const accuracy = (p: unknown, y: Tensor): number => scalar(mean(equal(p as Tensor, y)))
const mse = (p: unknown, y: Tensor): number => scalar(mean(square(sub(p as Tensor, y))))
const leaves = (t: FittedTree): number => t.left.filter((l) => l === -1).length

/** The depth of the deepest leaf of a tree stored in arrays of children. */
function depthOf(t: FittedTree, at = 0): number {
  const l = t.left[at] ?? -1
  const r = t.right[at] ?? -1
  return l === -1 ? 0 : 1 + Math.max(depthOf(t, l), depthOf(t, r))
}

describe('what a fitted tree must satisfy', () => {
  it('an unrestricted tree reproduces the labels and the targets of distinct training rows', () => {
    const c = decisionTreeClassifier().fit({ x: clean.x, y: clean.label, weights: clean.weights })
    expect(accuracy(c.predict?.(clean.x), clean.label)).toBe(1)
    const r = decisionTreeRegressor().fit({ x: clean.x, y: clean.target })
    expect(mse(r.predict?.(clean.x), clean.target)).toBeLessThan(1e-20)
  })

  it('with ties, missing values and weights, every criterion beats the constant prediction', () => {
    const classifiers = ['gini', 'entropy', 'gain_ratio'] as const
    for (const criterion of classifiers) {
      const f = decisionTreeClassifier({ criterion, maxDepth: 4 }).fit({
        x: table.x,
        y: table.classes,
        weights: table.weights,
      })
      expect(accuracy(f.predict?.(table.x), table.classes), criterion).toBeGreaterThan(0.6)
    }
    const counts = exp(mul(clean.target, 0.5))
    const regressors = ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'] as const
    for (const criterion of regressors) {
      const y = (criterion === 'poisson' ? counts : table.target) as Tensor
      const x = criterion === 'poisson' ? clean.x : table.x
      const f = decisionTreeRegressor({ criterion, maxDepth: 5 }).fit({ x, y })
      expect(mse(f.predict?.(x), y), criterion).toBeLessThan(0.7 * scalar(variance(y)))
    }
  })

  it('the limits hold: depth, leaves and leaf size, in every order of growth', () => {
    for (const growth of ['depth', 'breadth', 'best'] as const) {
      const limited = decisionTreeRegressor({
        growth,
        maxDepth: 4,
        minSamplesLeaf: 4,
        ...(growth === 'best' ? { maxLeafNodes: 7 } : {}),
      })
      const tree = limited.fit({ x: clean.x, y: clean.target }).params as unknown as FittedTree
      expect(depthOf(tree)).toBeLessThanOrEqual(4)
      if (growth === 'best') expect(leaves(tree)).toBeLessThanOrEqual(7)
      tree.left.forEach((l, i) => {
        if (l === -1) expect(tree.nSamples[i]).toBeGreaterThanOrEqual(4)
      })
    }
  })

  it('splits a category column by a subset of its codes', () => {
    // The label is 1 for the codes 0 and 3 of a column of five codes and 0 for the others; the other columns are noise.
    const n = 120
    const code = mod(mul(arange(n), 7), 5)
    const label = where(equal(code, 0), 1, where(equal(code, 3), 1, 0)) as Tensor
    const column = (j: number): Tensor => squeeze(sliceAxis(clean.x, 1, j, j + 1), 1) as Tensor
    const features = stack([column(0), code, column(3)], 1)
    const rows = sliceAxis(features, 0, 0, n) as Tensor
    const f = decisionTreeClassifier({ categorical: [1], maxDepth: 1 }).fit({ x: rows, y: label })
    expect(accuracy(f.predict?.(rows), label)).toBe(1)
  })

  it('a cost-complexity penalty is the pruning of the full tree', () => {
    const data = { x: table.x, y: table.classes, weights: table.weights }
    const full = decisionTreeClassifier().fit(data).params as unknown as FittedTree
    let before = leaves(full)
    for (const ccpAlpha of [0.002, 0.01, 0.05]) {
      const penalised = decisionTreeClassifier({ ccpAlpha }).fit(data).params as unknown as FittedTree
      expect(stateToJson(penalised as never)).toEqual(stateToJson(pruneTree(full, ccpAlpha) as never))
      expect(leaves(penalised)).toBeLessThanOrEqual(before)
      before = leaves(penalised)
    }
    expect(before).toBeLessThan(leaves(full))
  })
})

describe('a session and a resumed run', () => {
  it('a session read out of order gives the states it gave in order, and its fit is the fit', () => {
    const est = decisionTreeRegressor()
    const data = { x: clean.x, y: clean.target, weights: clean.weights }
    const s = est.session(data, { key: k })
    s.advance({ steps: 40 })
    const early = stateToJson(s.stateAt(9))
    s.advance({ steps: 60 })
    const middle = stateToJson(s.stateAt(55))
    s.advance({ steps: 300 })
    expect(stateToJson(s.stateAt(9))).toEqual(early)
    expect(stateToJson(s.stateAt(55))).toEqual(middle)
    expect(stateToJson(s.fittedAt(s.t).params as never)).toEqual(stateToJson(est.fit(data, { key: k }).params as never))
  })

  it('a run resumed from a stored state ends where the whole run ends, and the stored state is not changed by a run', () => {
    const td = treeData({ x: clean.x, y: clean.classes }, true, 'test')
    const options = {
      splitter: 'best',
      minSamplesSplit: 2,
      minSamplesLeaf: 1,
      minWeightFractionLeaf: 0,
      maxFeatures: 'all',
      minImpurityDecrease: 0,
      criterion: 'gini',
    } as const
    const info = { task: 'classification', classes: td.classes, nFeatures: td.x.d } as const
    const alg = growTreeAlgorithm(splitProblem(td, options), options, info)
    let at7: unknown
    for (const s of iterate(alg, { maxSteps: 7 })) at7 = s.state
    const stored = stateToJson(at7 as never)
    const resumed = (): unknown => {
      const r = runAlgorithm(alg, {
        maxSteps: 400,
        tracer: recorder(),
        policy: policies.teaching,
        start: { state: stored, step: 7, serialised: true },
      })
      return { steps: r.steps, state: stateToJson(r.state as never) }
    }
    const whole = runAlgorithm(alg, { maxSteps: 400, tracer: recorder(), policy: policies.teaching })
    const first = resumed()
    const second = resumed()
    expect(first).toEqual({ steps: whole.steps, state: stateToJson(whole.state as never) })
    expect(second).toEqual(first)
  })
})
