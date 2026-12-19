// The tree ensembles on a planted table (ties, missing values, three classes labelled 2, 5 and 9, weights): what a fit must satisfy
// however it is computed. A fit beats the constant prediction; the same data as nested arrays and as a tensor gives the same
// ensemble; a session run to its end gives the fit of the same ensemble, and read back at an earlier step gives a shorter one;
// the staged predictions end at the prediction; the probabilities are probabilities.
import { describe, expect, it } from 'vitest'
import { gaussianNB } from '../../testing/learn.ts'
import { plantedTable } from '../../testing/supervised.ts'
import type { Fitted } from '../estimator/estimator.ts'
import { key } from '../random/index.ts'
import {
  equal,
  exp,
  greater,
  mean,
  sliceAxis,
  square,
  squeeze,
  sub,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  variance,
  where,
} from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { adaBoostClassifier, adaBoostRegressor } from './adaboost.ts'
import { baggingClassifier, baggingRegressor } from './bagging.ts'
import { balancedBaggingClassifier, rusBoostClassifier } from './balanced.ts'
import { randomForestRegressor } from './forest.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor } from './gradient-boosting.ts'
import { histGradientBoostingClassifier, histGradientBoostingRegressor } from './histogram-boosting.ts'

const k = key(5)
const train = plantedTable(31, 140, 4)
const holes = plantedTable(51, 120, 4, 0.1)

const scalar = (v: unknown): number => toFlat(v as Tensor)[0] ?? Number.NaN

/** The share of the most common label: what a constant prediction scores. */
function majority(y: Tensor): number {
  const labels = toFlat(y)
  const counts = new Map<number, number>()
  for (const v of labels) counts.set(v, (counts.get(v) ?? 0) + 1)
  return Math.max(...counts.values()) / labels.length
}

const accuracy = (f: Fitted, x: Tensor, y: Tensor): number => scalar(mean(equal(f.predict?.(x) as Tensor, y)))
const mse = (f: Fitted, x: Tensor, y: Tensor): number => scalar(mean(square(sub(f.predict?.(x) as Tensor, y))))
const constantError = (y: Tensor): number => scalar(variance(y))
const params = (f: Fitted): unknown => stateToJson(f.params as never)

/** A fitted ensemble that can show its predictions stage by stage. */
type Staged = Fitted & { stagedPredict: (x: Tensor) => Tensor[] }

describe('AdaBoost classifier', () => {
  const data = { x: train.x, y: train.label, weights: train.weights }

  it('stumps by SAMME beat the majority label on the training table, weighted or not, three classes or two', () => {
    const est = adaBoostClassifier({ nEstimators: 25 })
    expect(accuracy(est.fit(data, { key: k }), train.x, train.label)).toBeGreaterThan(majority(train.label) + 0.05)
    expect(accuracy(est.fit({ x: train.x, y: train.label }, { key: k }), train.x, train.label)).toBeGreaterThan(
      majority(train.label) + 0.05,
    )
    expect(accuracy(est.fit({ x: train.x, y: train.binary }, { key: k }), train.x, train.binary)).toBeGreaterThan(
      majority(train.binary) + 0.05,
    )
  })

  it('SAMME.R on depth-2 trees fits a table with missing values and weights', () => {
    const est = adaBoostClassifier({
      nEstimators: 15,
      algorithm: 'SAMME.R',
      estimator: decisionTreeClassifier({ maxDepth: 2, record: 0 }),
    })
    const f = est.fit({ x: holes.x, y: holes.label, weights: holes.weights }, { key: k })
    expect(accuracy(f, holes.x, holes.label)).toBeGreaterThan(majority(holes.label) + 0.05)
    const proba = toArray(f.predictProba?.(holes.x) as Tensor) as number[][]
    for (const row of proba) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9)
  })

  it('takes the features as nested arrays or as a tensor alike, and a float32 tensor still learns', () => {
    const est = adaBoostClassifier({ nEstimators: 12, learningRate: 0.7 })
    const as = (x: unknown): { x: never; y: Tensor; weights: Tensor } => ({
      x: x as never,
      y: train.label,
      weights: train.weights,
    })
    const nested = est.fit(as(toArray(train.x)), { key: k })
    const dense = est.fit(as(train.x), { key: k })
    expect(params(dense)).toEqual(params(nested))
    const f32 = est.fit(as(tensor(toArray(train.x), { dtype: 'float32' })), { key: k })
    expect(accuracy(f32, train.x, train.label)).toBeGreaterThan(majority(train.label) + 0.03)
  })

  it('a base that is not a tree, and RUSBoost, which fits each member on its own sample, learn the two classes', () => {
    const binary = { x: train.x, y: train.binary }
    const bayes = adaBoostClassifier({ nEstimators: 8, estimator: gaussianNB() }).fit(binary, { key: k })
    expect(accuracy(bayes, train.x, train.binary)).toBeGreaterThan(majority(train.binary))
    const rus = rusBoostClassifier({ nEstimators: 8 }).fit(binary, { key: k })
    // An undersampling booster trades majority accuracy for the minority class: it stays well above chance.
    expect(accuracy(rus, train.x, train.binary)).toBeGreaterThan(0.65)
  })

  it('a session run to its end is the fit, and read back at an earlier step it is the shorter ensemble of the same run', () => {
    const est = adaBoostClassifier({ nEstimators: 14, algorithm: 'SAMME.R' })
    const s = est.session({ x: train.x, y: train.label }, { key: k, steps: 14 })
    s.advance({ steps: 6 })
    const early = stateToJson(s.stateAt(3))
    s.advance({ steps: 8 })
    // Reading an earlier step again after the run moved on gives the same state.
    expect(stateToJson(s.stateAt(3))).toEqual(early)
    expect(params(s.fittedAt(14))).toEqual(params(est.fit({ x: train.x, y: train.label }, { key: k })))
    const shorter = adaBoostClassifier({ nEstimators: 8, algorithm: 'SAMME.R' }).fit(
      { x: train.x, y: train.label },
      { key: k },
    )
    expect(params(s.fittedAt(8))).toEqual(params(shorter))
  })

  it('the staged predictions end at the prediction', () => {
    const f = adaBoostClassifier({ nEstimators: 6 }).fit(data, { key: k }) as Staged
    const staged = f.stagedPredict(holes.x)
    expect(staged.length).toBeGreaterThan(0)
    expect(toFlat(staged[staged.length - 1] as Tensor)).toEqual(toFlat(f.predict?.(holes.x) as Tensor))
  })
})

describe('bagging', () => {
  it('a classifier on labels 2, 5, 9 predicts only those labels, with probabilities that add to one, and beats the majority', () => {
    const f = baggingClassifier({ nEstimators: 5, estimator: decisionTreeClassifier({ maxDepth: 3, record: 0 }) }).fit(
      { x: train.x, y: train.label },
      { key: k },
    )
    for (const v of toFlat(f.predict?.(holes.x) as Tensor)) expect([2, 5, 9]).toContain(v)
    for (const row of toArray(f.predictProba?.(holes.x) as Tensor) as number[][]) {
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9)
    }
    expect(accuracy(f, train.x, train.label)).toBeGreaterThan(majority(train.label) + 0.05)
  })

  it('weights, a subspace of the features and no bootstrap still fit', () => {
    const est = baggingClassifier({ nEstimators: 4, maxFeatures: 0.5, bootstrap: false, maxSamples: 0.7 })
    const f = est.fit({ x: train.x, y: train.label, weights: train.weights }, { key: k })
    expect(accuracy(f, train.x, train.label)).toBeGreaterThan(majority(train.label))
  })

  it('balanced bagging and a regressor: a session run to its end is the fit, and the regressor beats the constant', () => {
    const balanced = balancedBaggingClassifier({ nEstimators: 4 })
    const sb = balanced.session({ x: train.x, y: train.label }, { key: k, steps: 4 })
    sb.advance({ steps: 4 })
    expect(params(sb.fittedAt(4))).toEqual(params(balanced.fit({ x: train.x, y: train.label }, { key: k })))
    const est = baggingRegressor({ nEstimators: 5 })
    const f = est.fit({ x: train.x, y: train.target }, { key: k })
    expect(mse(f, train.x, train.target)).toBeLessThan(0.7 * constantError(train.target))
    const sr = est.session({ x: train.x, y: train.target }, { key: k, steps: 5 })
    sr.advance({ steps: 5 })
    expect(params(sr.fittedAt(5))).toEqual(params(f))
  })
})

describe('AdaBoost regressor', () => {
  it.each(['linear', 'square', 'exponential'] as const)(
    'loss %s beats the constant and its staged predictions end at the prediction',
    (loss) => {
      const est = adaBoostRegressor({ nEstimators: 14, loss })
      const f = est.fit({ x: train.x, y: train.target, weights: train.weights }, { key: k }) as Staged
      expect(mse(f, train.x, train.target)).toBeLessThan(constantError(train.target))
      const staged = f.stagedPredict(holes.x)
      expect(toFlat(staged[staged.length - 1] as Tensor)).toEqual(toFlat(f.predict?.(holes.x) as Tensor))
    },
  )

  it('a session run to its end is the fit, and read back at an earlier step is the shorter ensemble', () => {
    const est = adaBoostRegressor({ nEstimators: 14, loss: 'square' })
    const s = est.session({ x: train.x, y: train.target }, { key: k, steps: 14 })
    s.advance({ steps: 14 })
    expect(params(s.fittedAt(14))).toEqual(params(est.fit({ x: train.x, y: train.target }, { key: k })))
    const shorter = adaBoostRegressor({ nEstimators: 8, loss: 'square' }).fit(
      { x: train.x, y: train.target },
      { key: k },
    )
    expect(params(s.fittedAt(8))).toEqual(params(shorter))
  })

  it('stumps as members (many tied predictions in the weighted median) still improve on the constant', () => {
    const est = adaBoostRegressor({ nEstimators: 20, estimator: decisionTreeRegressor({ maxDepth: 1, record: 0 }) })
    const f = est.fit({ x: train.x, y: train.target }, { key: k })
    expect(mse(f, train.x, train.target)).toBeLessThan(constantError(train.target))
  })

  it('stops at a perfect member: a target a depth-limited tree reproduces ends the run early and exactly', () => {
    const y = where(greater(squeeze(sliceAxis(train.x, 1, 0, 1), 1), 0), 1, -1) as Tensor
    const est = adaBoostRegressor({ nEstimators: 10, learningRate: 0.5 })
    const s = est.session({ x: train.x, y }, { key: k, steps: 10 })
    s.advance({ steps: 10 })
    expect(s.t).toBeLessThan(10)
    expect(mse(s.fittedAt(s.t), train.x, y)).toBeLessThan(1e-12)
  })
})

describe('gradient boosting, forests and histogram boosting', () => {
  it('a gradient-boosted regressor and a random forest beat the constant on rows they did not see', () => {
    const unseen = plantedTable(21, 90, 4)
    const gb = gradientBoostingRegressor({ nEstimators: 6, maxDepth: 3 }).fit(
      { x: holes.x, y: holes.target },
      { key: k },
    )
    expect(mse(gb, unseen.x, unseen.target)).toBeLessThan(constantError(unseen.target))
    const rf = randomForestRegressor({ nEstimators: 5, maxDepth: 5 }).fit({ x: holes.x, y: holes.target }, { key: k })
    expect(mse(rf, unseen.x, unseen.target)).toBeLessThan(constantError(unseen.target))
  })

  it('a subsampled gradient-boosted classifier gives probabilities and beats the majority', () => {
    const f = gradientBoostingClassifier({ nEstimators: 4, maxDepth: 2, subsample: 0.7 }).fit(
      { x: holes.x, y: holes.classes },
      { key: k },
    )
    for (const row of toArray(f.predictProba?.(holes.x) as Tensor) as number[][]) {
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9)
    }
    expect(accuracy(f, holes.x, holes.classes)).toBeGreaterThan(majority(holes.classes))
  })

  it('histogram boosting with missing values and weights, few bins, learns the target and the classes', () => {
    const r = histGradientBoostingRegressor({ nEstimators: 8, minSamplesLeaf: 4 }).fit(
      { x: holes.x, y: holes.target, weights: holes.weights },
      { key: k },
    )
    expect(mse(r, holes.x, holes.target)).toBeLessThan(constantError(holes.target))
    const c = histGradientBoostingClassifier({ nEstimators: 5, minSamplesLeaf: 3, maxBins: 8, l2: 0.5 }).fit(
      { x: holes.x, y: holes.classes },
      { key: k },
    )
    expect(accuracy(c, holes.x, holes.classes)).toBeGreaterThan(majority(holes.classes))
  })

  it('Poisson loss with early stopping predicts positive rates that follow the counts', () => {
    const counts = exp(sub(train.target, 0))
    const f = histGradientBoostingRegressor({
      nEstimators: 8,
      minSamplesLeaf: 4,
      loss: 'poisson',
      validationFraction: 0.2,
      nIterNoChange: 2,
    }).fit({ x: train.x, y: counts }, { key: k })
    const p = toFlat(f.predict?.(train.x) as Tensor)
    for (const v of p) expect(v).toBeGreaterThan(0)
    expect(scalar(sum(square(sub(f.predict?.(train.x) as Tensor, counts))))).toBeLessThan(
      scalar(sum(square(sub(counts, mean(counts))))),
    )
  })
})
