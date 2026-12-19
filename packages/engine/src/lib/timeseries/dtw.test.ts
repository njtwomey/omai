import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { generate } from '../data/index.ts'
import { shapeletSeries } from '../datasets/index.ts'
import { kernelRidgeClassifier } from '../kernel-methods/index.ts'
import { makePipeline } from '../learn/index.ts'
import { standardScaler } from '../learn/preprocessing/index.ts'
import { key } from '../random/index.ts'
import { dtwDistance } from '../signal/index.ts'
import { asTensor, item, sum, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import * as T from './index.ts'

/** Bumps, dips and steps at changing times: three classes that differ in shape, not in position. */
const shapes = (count: number, length: number, shift = 0): { x: number[][]; y: number[] } => {
  const y = Array.from({ length: count }, (_, i) => i % 3)
  const x = y.map((label, i) => {
    const at = 3 + ((i * 7 + shift) % (length - 10))
    return Array.from({ length }, (_, t) => {
      const noise = 0.15 * Math.sin(13 * t + 5 * i + shift)
      if (label === 2) return noise + (t >= at ? 2 : 0)
      return noise + (t >= at && t < at + 4 ? (label === 0 ? 3 : -3) : 0)
    })
  })
  return { x, y }
}

describe('soft-DTW', () => {
  const x = [0.3, -1, 0.8, 0.1, 1.4]
  const y = [1.1, 0.2, -0.4, 0.9]

  it('has the gradient that finite differences give, in both series', () => {
    const value = (a: number[], b: number[]): number => item(T.softDtw(a, b, { gamma: 0.7 }))
    const found = grad((p: { a: Tensor; b: Tensor }) => sum(T.softDtw(p.a, p.b, { gamma: 0.7 })))({
      a: asTensor(x) as Tensor,
      b: asTensor(y) as Tensor,
    })
    const [dx, dy] = [toFlat(found.a), toFlat(found.b)]
    const h = 1e-5
    const bumped = (v: number[], i: number, d: number): number[] => v.map((e, j) => (j === i ? e + d : e))
    x.forEach((_, i) => {
      expect(dx[i]).toBeCloseTo((value(bumped(x, i, h), y) - value(bumped(x, i, -h), y)) / (2 * h), 6)
    })
    y.forEach((_, i) => {
      expect(dy[i]).toBeCloseTo((value(x, bumped(y, i, h)) - value(x, bumped(y, i, -h))) / (2 * h), 6)
    })
  })

  it('tends to the squared DTW distance as gamma falls, from below', () => {
    const hard = dtwDistance(x, y, { stepPattern: 'symmetric1', cost: 'squared' }) ** 2
    const values = [1, 0.1, 0.01, 0.001].map((gamma) => item(T.softDtw(x, y, { gamma })))
    for (const v of values) expect(v).toBeLessThanOrEqual(hard + 1e-9)
    expect(values).toEqual([...values].sort((a, b) => a - b))
    expect(values.at(-1)).toBeCloseTo(hard, 2)
  })

  it('has a divergence that is zero for equal series and positive otherwise', () => {
    expect(T.softDtwDivergence(x, x, { gamma: 1 })).toBeCloseTo(0, 12)
    expect(T.softDtwDivergence(x, y, { gamma: 1 })).toBeGreaterThan(0)
  })
})

describe('nearest neighbours under DTW', () => {
  const train = shapes(30, 32)
  const test = shapes(12, 32, 5)

  it('finds with pruning what the full search finds, computing fewer distances', () => {
    let pruned = 0
    for (const query of test.x) {
      const fast = T.dtwSearch(query, train.x, { k: 3, window: 8 })
      const full = T.dtwSearch(query, train.x, { k: 3, window: 8, prune: false })
      expect(fast.indices).toEqual(full.indices)
      expect(fast.distances).toEqual(full.distances)
      expect(full.computed).toBe(30)
      pruned += full.computed - fast.computed
      // Every lower bound is below its distance.
      const all = toArray(T.dtwDistances([query], train.x, { window: 8 })) as number[][]
      for (const [j, b] of fast.bounds.entries()) expect(b).toBeLessThanOrEqual((all[0]?.[j] ?? 0) + 1e-9)
    }
    expect(pruned).toBeGreaterThan(0)
  })

  it('classifies shapes that move in time, and reports what the search did', () => {
    const fitted = T.dtwNeighboursClassifier().withObservables({ predict: 'all' }).fit(train)
    expect(fitted.score?.(test)).toBe(1)
    const q = fitted.query(test.x)
    expect(q.observed['query/neighbours'].indices.shape).toEqual([12, 1])
    expect(q.observed['query/bounds'].shape).toEqual([12, 30])
    expect(Math.max(...toFlat(q.observed['query/computed']))).toBeLessThanOrEqual(30)
    const [path] = fitted.alignments([test.x[0] as number[]])
    expect(path?.distance).toBeCloseTo(toFlat(q.observed['query/neighbours'].distances)[0] as number, 12)
  })

  it('takes series of different lengths', () => {
    const fitted = T.dtwNeighboursClassifier().fit({
      x: [
        [0, 0, 3, 0],
        [0, 0, 0, 0, 0, -3, 0],
      ],
      y: [4, 9],
    })
    expect(toFlat(fitted.predict([[0, 3, 0, 0, 0, 0]]))).toEqual([4])
  })
})

describe('DTW averages and clusters', () => {
  const data = shapes(18, 30)

  it('lowers the cost at every realignment', () => {
    const bumps = data.x.filter((_, i) => data.y[i] === 0)
    const costs: number[] = []
    let algorithm = T.dtwBarycentreAlgorithm(bumps, { init: 'mean' })
    for (let steps = 0; steps <= 6; steps++) {
      costs.push(runAlgorithm(algorithm, { maxSteps: steps }).state.cost)
      algorithm = T.dtwBarycentreAlgorithm(bumps, { init: 'mean' })
    }
    for (let i = 1; i < costs.length; i++) expect(costs[i]).toBeLessThanOrEqual((costs[i - 1] as number) + 1e-12)
    expect(costs.at(-1)).toBeLessThan(costs[0] as number)
  })

  it('lowers the soft-DTW objective from its start', () => {
    const bumps = data.x.filter((_, i) => data.y[i] === 0)
    const objective = (centre: number[]): number =>
      bumps.reduce((a, s) => a + item(T.softDtw(centre, s, { gamma: 0.1 })), 0) / bumps.length
    const found = T.softDtwBarycentre(bumps, { gamma: 0.1 })
    const start = T.dtwBarycentre(bumps, { maxSteps: 0 }).centre
    expect(found.cost).toBeCloseTo(objective(found.centre), 8)
    expect(objective(found.centre)).toBeLessThan(objective(start))
  })

  it('separates bumps, dips and steps that are at different times', () => {
    const fitted = T.dtwKMeans({ nClusters: 3 }).fit({ x: data.x }, { key: key(2) })
    const groups = [0, 1, 2].map((c) => new Set(fitted.params.labels.filter((_, i) => data.y[i] === c)))
    for (const g of groups) expect(g.size).toBe(1)
    expect(new Set(groups.map((g) => [...g][0])).size).toBe(3)
  })

  it('steps through its rounds with the inertia on the tape', () => {
    const fitted = T.dtwKMeans({ nClusters: 3 })
      .withObservables({ fit: 'all' })
      .fit({ x: data.x }, { key: key(2) })
    const inertia = fitted.observed['solver/inertia']
    const values = toFlat(inertia.values)
    expect(values.length).toBeGreaterThan(1)
    expect(values.at(-1)).toBeCloseTo(fitted.params.inertia, 12)
    // P3-17: the averages and the clusters are the model's, at dtw-kmeans/.
    expect(fitted.observed['dtw-kmeans/labels'].values.at(-1)?.shape).toEqual([data.x.length])
    expect(toFlat(fitted.observed['dtw-kmeans/labels'].values.at(-1) as never)).toEqual(fitted.params.labels)
    expect(fitted.observed['dtw-kmeans/centres'].values.at(-1)?.shape[0]).toBe(3)
  })
})

describe('ROCKET features', () => {
  const knobs = { n: 90, length: 60, classes: 3, noise: 0.3 }
  const train = generate(shapeletSeries, { knobs, key: key(1) }).data
  const test = generate(shapeletSeries, { knobs, key: key(2) }).data

  it('let a linear classifier find planted patterns that the raw values hide', () => {
    const linear = () => [standardScaler(), kernelRidgeClassifier({ kernel: 'linear', alpha: 100 })] as const
    const raw = makePipeline(...linear()).fit(train)
    const features = makePipeline(T.rocket({ nKernels: 100 }), ...linear()).fit(train, { key: key(3) })
    const score = features.score?.(test) ?? 0
    expect(score).toBeGreaterThan(0.85)
    expect(score).toBeGreaterThan((raw.score?.(test) ?? 1) + 0.2)
  })

  it('draws the same kernels from the same key and reports them', () => {
    const fit = () =>
      T.rocket({ nKernels: 10 })
        .withObservables({ fit: 'all' })
        .fit(train, { key: key(5) })
    const a = fit()
    expect(a.params.kernels).toEqual(fit().params.kernels)
    expect(toFlat(a.observed['kernel/dilations'])).toEqual(a.kernels.map((k) => k.dilation))
    const [first] = a.activations(train.x, 0)
    const features = a.transform(train.x)
    expect(Math.max(...(first as number[]))).toBeCloseTo(toFlat(features)[1] as number, 12)
  })

  it('handles series shorter than its kernels', () => {
    const fitted = T.rocket({ nKernels: 20 }).fit({ x: [[1, 2, 3, 4, 5]] })
    expect(toFlat(fitted.transform([[1, 2, 3, 4, 5]])).every(Number.isFinite)).toBe(true)
  })
})
