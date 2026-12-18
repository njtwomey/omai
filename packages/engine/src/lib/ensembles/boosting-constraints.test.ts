import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor, gradientBoostingSurvival } from './gradient-boosting.ts'
import { histGradientBoostingClassifier, histGradientBoostingRegressor } from './histogram-boosting.ts'

const draw = (seed: number, n: number): number[][] => toArray(normal(key(seed), [n, 3])) as number[][]

/** Data whose shape disagrees with both constraints: it waves in the first feature and rises in the second. */
const data = (seed: number) => {
  const x = draw(seed, 90)
  const noise = draw(seed + 1000, 90)
  const y = x.map((r, i) => Math.sin(3 * (r[0] as number)) + (r[1] as number) + 0.3 * (noise[i]?.[0] as number))
  return { x, y }
}

/** The smallest step, in the constrained direction, of the answers along grids that move one feature. */
const worstStep = (answer: (q: number[][]) => number[], seed: number, feature: number, sign: number): number =>
  Math.min(
    ...draw(seed + 2000, 5).map((base) => {
      const line = Array.from({ length: 41 }, (_, t) => base.map((v, j) => (j === feature ? -3 + (6 * t) / 40 : v)))
      const out = answer(line)
      return Math.min(...out.slice(1).map((v, i) => sign * (v - (out[i] as number))))
    }),
  )

const flat = (predict: (q: TensorLike) => TensorLike) => (q: number[][]) => toFlat(predict(q) as never)

const monotonic = [1, -1, 0]
const few = { monotonic, nEstimators: 15 }

describe('monotonic boosting', () => {
  const regressors = {
    exact: () => gradientBoostingRegressor(few),
    'exact, absolute error': () => gradientBoostingRegressor({ ...few, loss: 'absolute_error' }),
    'exact, quantile': () => gradientBoostingRegressor({ ...few, loss: 'quantile', alpha: 0.8 }),
    'exact, huber': () => gradientBoostingRegressor({ ...few, loss: 'huber' }),
    'exact, newton leaves': () => gradientBoostingRegressor({ ...few, leaves: 'newton', l2: 1 }),
    'exact, subsampled': () => gradientBoostingRegressor({ ...few, subsample: 0.6 }),
    histogram: () => histGradientBoostingRegressor({ ...few, minSamplesLeaf: 4 }),
    'histogram, absolute error': () =>
      histGradientBoostingRegressor({ ...few, minSamplesLeaf: 4, loss: 'absolute_error' }),
    'histogram, quantile': () =>
      histGradientBoostingRegressor({ ...few, minSamplesLeaf: 4, loss: 'quantile', alpha: 0.2 }),
  }

  it.each(Object.entries(regressors))('predicts in order on a grid: %s', (_name, make) => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 500 }), (seed) => {
        const fitted = make().fit(data(seed), { key: key(seed) })
        expect(worstStep(flat(fitted.predict), seed, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
        expect(worstStep(flat(fitted.predict), seed, 1, -1)).toBeGreaterThanOrEqual(-1e-12)
      }),
      { numRuns: 6 },
    )
  })

  it.each([
    ['exact', () => gradientBoostingClassifier(few)],
    ['exact, exponential', () => gradientBoostingClassifier({ ...few, loss: 'exponential' })],
    ['histogram', () => histGradientBoostingClassifier({ ...few, minSamplesLeaf: 4 })],
  ] as const)('orders the probability of the second class: %s', (_name, make) => {
    const { x, y } = data(7)
    const fitted = make().fit({ x, y: y.map((v) => (v > 0 ? 1 : 0)) }, { key: key(7) })
    const second = (q: number[][]): number[] => toFlat(fitted.predictProba?.(q) as never).filter((_, i) => i % 2 === 1)
    expect(worstStep(second, 7, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
    expect(worstStep(second, 7, 1, -1)).toBeGreaterThanOrEqual(-1e-12)
  })

  it('orders a survival risk score', () => {
    const { x } = data(9)
    const y = x.map((r, i) => [Math.exp(-(r[0] as number)) + (i % 7) / 10, i % 4 === 0 ? 0 : 1])
    const fitted = gradientBoostingSurvival(few).fit({ x, y })
    expect(worstStep(flat(fitted.predict), 9, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
  })

  it.each([
    ['exact', () => gradientBoostingRegressor({ ...few, nEstimators: 5 })],
    ['histogram', () => histGradientBoostingRegressor({ ...few, nEstimators: 5, minSamplesLeaf: 4 })],
  ] as const)('reports what the constraints did at each stage: %s', (_name, make) => {
    const fitted = make()
      .withObservables({ fit: { 'boost/refused': true, 'boost/clipped': true, 'boost/splitFeatures': true } })
      .fit(data(4))
    const refused = toFlat(fitted.observed['boost/refused'].values)
    expect(refused).toHaveLength(5)
    expect(Math.max(...refused)).toBeGreaterThan(0)
    expect(toFlat(fitted.observed['boost/clipped'].values)).toHaveLength(5)
    const used = toFlat(fitted.observed['boost/splitFeatures'].values[0] as never)
    expect(used).toEqual(fitted.params.stages[0]?.[0]?.feature.filter((f) => f >= 0))
  })

  it('refuses constraints that mean nothing', () => {
    const x = draw(1, 12)
    const three = { x, y: x.map((_, i) => i % 3) }
    expect(() => gradientBoostingClassifier({ monotonic }).fit(three)).toThrow(/two classes/)
    expect(() => histGradientBoostingClassifier({ monotonic }).fit(three)).toThrow(/two classes/)
    expect(() => histGradientBoostingRegressor({ monotonic: [1] }).fit(data(1))).toThrow(/3 features/)
    expect(() => gradientBoostingRegressor({ monotonic, categorical: [0] }).fit(data(1))).toThrow(/categorical/)
    expect(() => histGradientBoostingRegressor({ categorical: [3] }).fit(data(1))).toThrow(/feature 3/)
    expect(() => histGradientBoostingRegressor({ categorical: [0], maxBins: 16 }).fit(data(1))).toThrow(/maxBins/)
  })
})

describe('interaction constraints in boosting', () => {
  it.each([
    ['exact', () => gradientBoostingRegressor({ nEstimators: 8, interactions: [[0, 1]] })],
    ['histogram', () => histGradientBoostingRegressor({ nEstimators: 8, interactions: [[0, 1]], minSamplesLeaf: 4 })],
  ] as const)('keeps every path of every tree within one group: %s', (_name, make) => {
    const fitted = make().fit(data(2))
    for (const [tree] of fitted.params.stages) {
      if (tree === undefined) throw new Error('no tree')
      const walk = (node: number, above: readonly number[]): void => {
        const left = tree.left[node] as number
        if (left < 0) {
          // Feature 2 is in no group, so it may only be split on with itself.
          expect(above.every((f) => f < 2) || above.every((f) => f === 2)).toBe(true)
          return
        }
        const next = [...above, tree.feature[node] as number]
        walk(left, next)
        walk(tree.right[node] as number, next)
      }
      walk(0, [])
    }
  })
})

describe('categorical features in boosting', () => {
  // Eight categories whose means have no order in the codes.
  const means = [3, -2, 5, 0, -4, 1, 4, -1]
  const x = Array.from({ length: 160 }, (_, i) => [i % 8])
  const y = x.map(([c = 0]) => means[c] as number)

  it.each([
    ['exact', () => gradientBoostingRegressor({ categorical: [0], nEstimators: 1, learningRate: 1, maxDepth: 1 })],
    [
      'histogram',
      () => histGradientBoostingRegressor({ categorical: [0], nEstimators: 1, learningRate: 1, maxDepth: 1 }),
    ],
  ] as const)('takes the best subset of the codes in one split: %s', (_name, make) => {
    const [tree] = make().fit({ x, y }).params.stages[0] ?? []
    // With equal counts the best split of a squared error puts the categories above some mean on one side.
    const spread = (codes: readonly number[]): number => {
      const inside = codes.reduce((a, c) => a + (means[c] as number), 0)
      const outside = means.reduce((a, v) => a + v, 0) - inside
      return inside ** 2 / codes.length + outside ** 2 / (8 - codes.length)
    }
    const subsets = Array.from({ length: 254 }, (_, m) => means.map((_, c) => c).filter((c) => ((m + 1) >> c) & 1))
    const best = Math.max(...subsets.map(spread))
    expect(spread(tree?.categories[0] ?? [])).toBeCloseTo(best, 10)
  })

  it.each([
    ['exact', () => gradientBoostingRegressor({ categorical: [0], nEstimators: 20 })],
    ['histogram', () => histGradientBoostingRegressor({ categorical: [0], nEstimators: 20, minSamplesLeaf: 4 })],
  ] as const)('reads a code it was not trained on as a missing value: %s', (_name, make) => {
    const fitted = make().fit({ x, y })
    expect(fitted.params.categories).toEqual([{ feature: 0, codes: [0, 1, 2, 3, 4, 5, 6, 7] }])
    const unseen = toFlat(fitted.predict([[99], [-1], [Number.NaN]]) as never)
    expect(unseen[0]).toBe(unseen[2])
    expect(unseen[1]).toBe(unseen[2])
    expect(toFlat(fitted.predict([[2]]) as never)[0]).toBeGreaterThan(toFlat(fitted.predict([[4]]) as never)[0] ?? 0)
  })

  it.each([
    ['exact', () => gradientBoostingRegressor({ categorical: [0], nEstimators: 3 })],
    ['histogram', () => histGradientBoostingRegressor({ categorical: [0], nEstimators: 3, minSamplesLeaf: 4 })],
  ] as const)('reports the splits it took by category: %s', (_name, make) => {
    const fitted = make()
      .withObservables({ fit: { 'boost/categorySplits': true } })
      .fit({ x, y })
    const [first] = fitted.observed['boost/categorySplits'].values
    const [tree] = fitted.params.stages[0] ?? []
    const taken = tree?.categories.filter((codes) => codes.length > 0) ?? []
    expect(toFlat(first?.codes as never)).toEqual(taken.flat())
    expect(toFlat(first?.feature as never)).toEqual(taken.map(() => 0))
  })
})

describe('numeric features with missing values', () => {
  it('can split the rows that have a value from the rows that lack it (scikit-learn’s rule)', () => {
    const x = Array.from({ length: 60 }, (_, i) => [i % 3 === 0 ? Number.NaN : i / 60])
    const y = x.map(([v = 0]) => (Number.isNaN(v) ? 3 : 0))
    const fitted = histGradientBoostingRegressor({ nEstimators: 1, learningRate: 1, minSamplesLeaf: 4 }).fit({ x, y })
    expect(fitted.params.stages[0]?.[0]?.threshold[0]).toBe(Number.MAX_VALUE)
    expect(toFlat(fitted.predict([[0.5], [Number.NaN]]) as never).map(Math.round)).toEqual([0, 3])
  })
})
