import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { extraTreesRegressor, randomForestClassifier, randomForestRegressor } from '../ensembles/index.ts'
import { key, normal } from '../random/index.ts'
import { type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor, extraTreeRegressor } from './decision-tree.ts'
import type { FittedTree } from './tree.ts'

const draw = (seed: number, n: number): number[][] => toArray(normal(key(seed), [n, 3])) as number[][]

/** Data whose shape disagrees with both constraints: it waves in the first feature and rises in the second. */
const data = (seed: number) => {
  const x = draw(seed, 80)
  const noise = draw(seed + 1000, 80)
  const y = x.map((r, i) => Math.sin(3 * (r[0] as number)) + (r[1] as number) + 0.3 * (noise[i]?.[0] as number))
  return { x, y }
}

/** Queries that move one feature up a grid while the others stay where a random row has them. */
const lines = (seed: number, feature: number): number[][][] =>
  draw(seed + 2000, 6).map((base) =>
    Array.from({ length: 41 }, (_, t) => base.map((v, j) => (j === feature ? -3 + (6 * t) / 40 : v))),
  )

/** The smallest step, in the constrained direction, of the predictions along the grids. */
const worstStep = (answer: (q: number[][]) => number[], seed: number, feature: number, sign: number): number =>
  Math.min(
    ...lines(seed, feature).map((line) => {
      const out = answer(line)
      return Math.min(...out.slice(1).map((v, i) => sign * (v - (out[i] as number))))
    }),
  )

const flat = (predict: (q: TensorLike) => TensorLike) => (q: number[][]) => toFlat(predict(q) as never)

const monotonic = [1, -1, 0]

describe('monotonic constraints', () => {
  const regressors = {
    'squared error': () => decisionTreeRegressor({ monotonic }),
    'absolute error': () => decisionTreeRegressor({ monotonic, criterion: 'absolute_error' }),
    'best-first': () => decisionTreeRegressor({ monotonic, maxLeafNodes: 12 }),
    pruned: () => decisionTreeRegressor({ monotonic, ccpAlpha: 0.01 }),
    'random splitter': () => extraTreeRegressor({ monotonic }),
    forest: () => randomForestRegressor({ monotonic, nEstimators: 5 }),
    'extra forest': () => extraTreesRegressor({ monotonic, nEstimators: 5 }),
  }

  it.each(Object.entries(regressors))('hold on a grid: %s', (_name, make) => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 500 }), (seed) => {
        const fitted = make().fit(data(seed), { key: key(seed) })
        const answer = flat(fitted.predict)
        expect(worstStep(answer, seed, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
        expect(worstStep(answer, seed, 1, -1)).toBeGreaterThanOrEqual(-1e-12)
      }),
      { numRuns: 8 },
    )
  })

  it.each([
    ['tree', () => decisionTreeClassifier({ monotonic })],
    ['forest', () => randomForestClassifier({ monotonic, nEstimators: 5 })],
  ] as const)('hold for the probability of the second class: %s', (_name, make) => {
    const { x, y } = data(7)
    const fitted = make().fit({ x, y: y.map((v) => (v > 0 ? 1 : 0)) }, { key: key(7) })
    const second = (q: number[][]): number[] => toFlat(fitted.predictProba?.(q) as never).filter((_, i) => i % 2 === 1)
    expect(worstStep(second, 7, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
    expect(worstStep(second, 7, 1, -1)).toBeGreaterThanOrEqual(-1e-12)
  })

  it('hold over the observed values when others are missing', () => {
    const { x, y } = data(3)
    const holed = x.map((r, i) => r.map((v, j) => ((i + 2 * j) % 7 === 0 ? Number.NaN : v)))
    const fitted = decisionTreeRegressor({ monotonic }).fit({ x: holed, y })
    expect(worstStep(flat(fitted.predict), 3, 0, 1)).toBeGreaterThanOrEqual(-1e-12)
    expect(worstStep(flat(fitted.predict), 3, 1, -1)).toBeGreaterThanOrEqual(-1e-12)
  })

  it('cost fit on data that runs the other way, and can be watched doing so', () => {
    const d = data(11)
    const free = decisionTreeRegressor({ maxDepth: 4 }).fit(d)
    const fitted = decisionTreeRegressor({ maxDepth: 4, monotonic })
      .withObservables({ fit: { 'tree/bounds': true, 'tree/refused': true, 'tree/split': true } })
      .fit(d)
    expect(fitted.score?.(d)).toBeLessThan(free.score?.(d) as number)
    const refused = toFlat(fitted.observed['tree/refused'].values)
    expect(refused.length).toBe(fitted.params.feature.length)
    expect(Math.max(...refused)).toBeGreaterThan(0)
    const bounds = fitted.observed['tree/bounds'].values
    expect(bounds[0]).toEqual({ lower: Number.NEGATIVE_INFINITY, upper: Number.POSITIVE_INFINITY })
    // Every node's value lies within the bounds reported for it (depth first: the step is the node's id).
    for (const [node, { lower, upper }] of bounds.entries()) {
      const value = fitted.params.value[node]?.[0] as number
      expect(value).toBeGreaterThanOrEqual(lower)
      expect(value).toBeLessThanOrEqual(upper)
    }
  })

  it('report a classifier’s bounds as probabilities of the second class', () => {
    const fitted = decisionTreeClassifier({ monotonic: [1] })
      .withObservables({ fit: { 'tree/bounds': true } })
      .fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] })
    const bounds = fitted.observed['tree/bounds'].values
    expect(bounds[1]?.upper).toBeCloseTo(0.5, 12)
    expect(bounds[2]?.lower).toBeCloseTo(0.5, 12)
  })

  it('are refused where they mean nothing', () => {
    const x = draw(1, 9)
    expect(() => decisionTreeClassifier({ monotonic: [1, 0, 0] }).fit({ x, y: x.map((_, i) => i % 3) })).toThrow(
      /two classes/,
    )
    expect(() => decisionTreeRegressor({ monotonic: [1] }).fit({ x, y: x.map((_, i) => i) })).toThrow(/3 features/)
    expect(() => decisionTreeRegressor({ monotonic: [2, 0, 0] }).fit({ x, y: x.map((_, i) => i) })).toThrow(
      /-1, 0 or 1/,
    )
    expect(() =>
      decisionTreeRegressor({ monotonic: [1, 0, 0], categorical: [0] }).fit({ x, y: x.map((_, i) => i) }),
    ).toThrow(/categorical/)
  })
})

/** The features tested on the way to each leaf of a tree. */
const paths = (t: FittedTree, node = 0, above: readonly number[] = []): number[][] => {
  const l = t.left[node] as number
  if (l < 0) return [[...above]]
  const next = [...above, t.feature[node] as number]
  return [...paths(t, l, next), ...paths(t, t.right[node] as number, next)]
}

describe('interaction constraints', () => {
  const x = toArray(normal(key(5), [120, 4])) as number[][]
  const y = x.map(([a = 0, b = 0, c = 0, d = 0]) => a * c + b * d + a)
  const groups = [[0, 1], [2]]
  // Feature 3 is in no group, so it is alone in a group of its own.
  const within = (path: readonly number[]): boolean =>
    [[0, 1], [2], [3]].some((group) => path.every((f) => group.includes(f)))

  it.each([
    ['depth', () => decisionTreeRegressor({ interactions: groups, maxDepth: 6 })],
    ['best-first', () => decisionTreeRegressor({ interactions: groups, maxLeafNodes: 15 })],
  ] as const)('keep every path within one group: %s', (_name, make) => {
    const fitted = make().fit({ x, y })
    const found = paths(fitted.params)
    expect(found.every(within)).toBe(true)
    expect(found.some((p) => new Set(p).size === 2)).toBe(true)
  })

  it('show the features each node was allowed', () => {
    const fitted = decisionTreeRegressor({ interactions: groups, maxDepth: 2 })
      .withObservables({ fit: { 'tree/allowed': true } })
      .fit({ x, y })
    const allowed = fitted.observed['tree/allowed'].values.map((a) => toFlat(a))
    expect(allowed[0]).toEqual([0, 1, 2, 3])
    const root = fitted.params.feature[0] as number
    expect(allowed[1]).toEqual(root < 2 ? [0, 1] : [root])
  })
})
