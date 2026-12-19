import { describe, expect, it } from 'vitest'
import { pairwiseDistances } from '../distances/index.ts'
import { revive, serialiseFitted } from '../estimator/estimator.ts'
import { key, normal } from '../random/index.ts'
import type { DictSpace } from '../space/index.ts'
import { mul, round, toFlat, zeros } from '../tensor/index.ts'
import { exportRun, parseRun, readChannel } from '../trace/index.ts'
import {
  K_CLASSIFIER_CHANNELS,
  kNeighboursClassifier,
  kNeighboursRegressor,
  type NeighbourHits,
  nearestCentroid,
  neighbourIndex,
  neighbourWeights,
  radiusNeighboursClassifier,
  radiusNeighboursRegressor,
  shrunkenCentroidPath,
} from './neighbours.ts'

const data = {
  x: [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [8, 8],
    [8, 9],
    [9, 8],
    [9, 9],
  ],
  y: [0, 0, 0, 0, 1, 1, 1, 1],
}

describe('neighbour search', () => {
  it('agrees across the brute force and both trees', () => {
    const pts = Array.from({ length: 60 }, (_, i) => [Math.sin(i * 1.7) * 5, Math.cos(i * 0.9) * 5, (i % 7) - 3])
    const q = [
      [0.3, 0.2, 0.1],
      [4, -4, 2],
    ]
    const brute = neighbourIndex(pts, { algorithm: 'brute' }).nearest(q, 5)
    for (const algorithm of ['kd-tree', 'ball-tree'] as const) {
      const tree = neighbourIndex(pts, { algorithm, leafSize: 4 }).nearest(q, 5)
      expect(tree.map((h) => h.indices)).toEqual(brute.map((h) => h.indices))
    }
    const radius = neighbourIndex(pts, { algorithm: 'kd-tree', leafSize: 4 }).within(q, 3)
    expect(radius.map((h) => h.indices)).toEqual(
      neighbourIndex(pts)
        .within(q, 3)
        .map((h) => h.indices),
    )
  })

  it('takes a tree under auto once the index outgrows leafSize * 2^d times the metric factor, brute force before', () => {
    // The rule is the measured crossover: a tree must split every coordinate once, and Manhattan, Chebyshev and Minkowski
    // move the size by 4, 1/4 and 1/16. The points are all zero: only the size and the dimension decide.
    const pick = (n: number, d: number, search: Parameters<typeof neighbourIndex>[1] = {}): string =>
      neighbourIndex(zeros([n, d]), search).algorithm
    // Euclidean, 30 points per leaf: 120, 240, 480 and 7680 points at two, three, four and eight dimensions.
    expect([pick(120, 2), pick(121, 2)]).toEqual(['brute', 'kd-tree'])
    expect([pick(240, 3), pick(241, 3)]).toEqual(['brute', 'kd-tree'])
    expect([pick(480, 4), pick(481, 4)]).toEqual(['brute', 'kd-tree'])
    expect([pick(7680, 8), pick(7681, 8)]).toEqual(['brute', 'kd-tree'])
    // Fifteen dimensions is brute force for any index that fits in memory.
    expect(pick(20000, 15)).toBe('brute')
    // The leaf size moves it: ten points per leaf, 40 points at two dimensions.
    expect([pick(40, 2, { leafSize: 10 }), pick(41, 2, { leafSize: 10 })]).toEqual(['brute', 'kd-tree'])
    // Manhattan: 4 x 240 at three dimensions; Chebyshev: 240 / 4; Minkowski: 240 / 16.
    expect([pick(960, 3, { metric: 'manhattan' }), pick(961, 3, { metric: 'manhattan' })]).toEqual(['brute', 'kd-tree'])
    expect([pick(60, 3, { metric: 'chebyshev' }), pick(61, 3, { metric: 'chebyshev' })]).toEqual(['brute', 'kd-tree'])
    const minkowski = { metric: 'minkowski', metricOptions: { p: 3 } } as const
    expect([pick(15, 3, minkowski), pick(16, 3, minkowski)]).toEqual(['brute', 'kd-tree'])
    // A metric without a tree is brute force at any size; an explicit algorithm is not second-guessed.
    expect(pick(5000, 2, { metric: 'cosine' })).toBe('brute')
    expect(pick(5000, 2, { algorithm: 'brute' })).toBe('brute')
    expect(pick(10, 15, { algorithm: 'ball-tree' })).toBe('ball-tree')
  })

  it('answers many queries in blocks exactly as it answers them one at a time', () => {
    // 3000 points: a block is 699 queries, so 1500 queries take three blocks (699, 699 and 102).
    const points = normal(key(11), [3000, 3])
    const queries = normal(key(12), [1500, 3])
    const index = neighbourIndex(points, { algorithm: 'brute' })
    const rows = toFlat(queries)
    const whole = index.nearest(queries, 4)
    const within = index.within(queries, 0.3)
    expect(whole).toHaveLength(1500)
    expect(within).toHaveLength(1500)
    for (const i of [0, 1, 698, 699, 700, 1397, 1398, 1399, 1499]) {
      const one = [[rows[i * 3] ?? 0, rows[i * 3 + 1] ?? 0, rows[i * 3 + 2] ?? 0]]
      expect(whole[i]).toEqual(index.nearest(one, 4)[0])
      expect(within[i]).toEqual(index.within(one, 0.3)[0])
    }
    // And the answers are those of the tree.
    const tree = neighbourIndex(points, { algorithm: 'kd-tree' }).nearest(queries, 4)
    expect(whole.map((h) => h.indices)).toEqual(tree.map((h) => h.indices))
  })

  it('refuses a tree for a metric it cannot serve, and defaults seuclidean to the data variances', () => {
    expect(() => neighbourIndex([[0], [1]], { algorithm: 'kd-tree', metric: 'cosine' })).toThrow(/supports/)
    const hits = neighbourIndex(
      [
        [0, 0],
        [1, 10],
        [2, 0],
      ],
      { metric: 'seuclidean' },
    ).nearest([[0, 0]], 3)[0]
    expect(hits?.indices).toEqual([0, 1, 2])
    expect(
      neighbourIndex([
        [0, 0],
        [1, 10],
        [3, 0],
      ]).nearest([[0, 0]], 3)[0]?.indices,
    ).toEqual([0, 2, 1])
  })

  it('weights by inverse distance and gives a zero distance all the weight', () => {
    expect(neighbourWeights([1, 2, 4], 'distance')).toEqual([1, 0.5, 0.25])
    expect(neighbourWeights([0, 0, 3], 'distance')).toEqual([1, 1, 0])
    expect(neighbourWeights([5, 7], 'uniform')).toEqual([1, 1])
  })
})

describe('neighbour learners', () => {
  it('classifies, gives probabilities and neighbours, and survives serialisation', () => {
    const fitted = kNeighboursClassifier({ nNeighbors: 3 }).fit(data)
    expect(
      toFlat(
        fitted.predict([
          [0.4, 0.4],
          [8.5, 8.5],
        ]),
      ),
    ).toEqual([0, 1])
    expect(toFlat(fitted.predictProba([[1, 1]]))).toEqual([1, 0])
    expect(toFlat(fitted.neighbours([[0, 0.1]]).indices)[0]).toBe(0)
    expect(fitted.score(data)).toBe(1)
    const est = kNeighboursClassifier({ nNeighbors: 3 })
    const back = revive(est, JSON.parse(JSON.stringify(serialiseFitted(est.fit(data)))))
    expect(toFlat(back.predict([[8, 8]]))).toEqual([1])
  })

  it('shows the memory filling: a session probes the model on the first rows', () => {
    const est = kNeighboursClassifier({ nNeighbors: 1 })
    const s = est.session(data, { key: key(0), logs: 'all' })
    s.advance({ steps: 5 })
    expect(s.probe(2, 'model/params')).toMatchObject({
      x: [
        [0, 0],
        [0, 1],
        [1, 0],
      ],
    })
    // Early on only the first class has been seen, so every query is class 0.
    expect(toFlat(s.fittedAt(3).predict([[9, 9]]))).toEqual([0])
    expect(toFlat(s.fittedAt(5).predict([[9, 9]]))).toEqual([1])
    expect(Object.keys(s.contract)).toContain('solver/rows')
    expect(s.probe(3, 'model/predictions')).toEqual([0, 0, 0, 0, 0, 0, 0, 0])
  })

  it('regresses with the weighted mean of the neighbours', () => {
    const f = kNeighboursRegressor({ nNeighbors: 2, weights: 'distance' }).fit({ x: [[0], [1], [3]], y: [0, 10, 30] })
    expect(toFlat(f.predict([[0.25]]))[0]).toBeCloseTo((0 / 0.25 + 10 / 0.75) / (1 / 0.25 + 1 / 0.75), 12)
    expect(toFlat(f.predict([[1]]))).toEqual([10])
  })

  it('falls back on the outlier label in the radius learners', () => {
    const rc = radiusNeighboursClassifier({ radius: 1.5, outlierLabel: 7 }).fit(data)
    expect(
      toFlat(
        rc.predict([
          [0.5, 0.5],
          [50, 50],
        ]),
      ),
    ).toEqual([0, 7])
    expect(Array.from(toFlat(rc.predictProba([[50, 50]])))).toEqual([0, 0])
    expect(() =>
      radiusNeighboursClassifier({ radius: 1.5 })
        .fit(data)
        .predict([[50, 50]]),
    ).toThrow(/outlierLabel/)
    expect(
      toFlat(
        radiusNeighboursClassifier({ radius: 1.5, outlierLabel: 'most-frequent' })
          .fit(data)
          .predict([[50, 50]]),
      ),
    ).toEqual([0])
    expect(
      toFlat(
        radiusNeighboursRegressor({ radius: 1 })
          .fit(data)
          .predict([[50, 50]]),
      )[0],
    ).toBeNaN()
  })
})

describe('nearest centroid', () => {
  it('predicts the nearest centroid and shrinks features away along the path', () => {
    const x = [
      [0, 5],
      [0.2, 4],
      [4, 5.1],
      [4.2, 4.9],
      [0.1, 5.2],
      [4.1, 5],
    ]
    const y = [0, 0, 1, 1, 0, 1]
    const f = nearestCentroid().fit({ x, y })
    expect(
      toFlat(
        f.predict([
          [0, 5],
          [4, 5],
        ]),
      ),
    ).toEqual([0, 1])
    const path = shrunkenCentroidPath({ x, y }, [0, 0.5, 1000])
    expect(path.map((p) => p.nActive)).toEqual([2, path[1]?.nActive ?? 0, 0])
    expect(path[0]?.active).toEqual([true, true])
    expect(path[2]?.active).toEqual([false, false])
    const shrunk = nearestCentroid({ shrinkThreshold: 1000 }).fit({ x, y })
    expect(shrunk.params.centroids[0]).toEqual(shrunk.params.datasetCentroid)
  })

  it('runs as a session over the rows', () => {
    const s = nearestCentroid().session(data, { key: key(0), logs: 'all' })
    s.advance({ steps: 8 })
    expect(s.fittedAt(7).params.classes).toEqual([0, 1])
    expect(s.fittedAt(3).params.classes).toEqual([0])
  })
})

describe('the channels of the neighbour learners', () => {
  const query = [
    [0.4, 0.3],
    [8.6, 8.2],
  ]

  it('observes nothing until it is switched on: the fit and the query record no channel', () => {
    const fitted = kNeighboursClassifier({ nNeighbors: 3 }).fit(data)
    expect(fitted.observed).toEqual({})
    expect(fitted.run.events.map((e) => e.type)).toEqual(['run', 'end'])
    const q = fitted.query(query)
    expect(q.observed).toEqual({})
    expect(q.run.events).toEqual([])
    expect(toFlat(q.predicted)).toEqual([0, 1])
  })

  it('gives a query the answers of the plain verbs and what was observed, from one search', () => {
    const fitted = kNeighboursClassifier({ nNeighbors: 3, weights: 'distance' })
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(data)
    const { observed } = fitted
    expect(toFlat(observed['solver/rows'].values)).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
    const q = fitted.query(query)
    const near = fitted.neighbours(query)
    expect(toFlat(q.observed['query/neighbours'].indices)).toEqual(toFlat(near.indices))
    expect(toFlat(q.observed['query/neighbours'].distances)).toEqual(toFlat(near.distances))
    expect([near.indices.dtype, near.indices.shape]).toEqual(['int32', [2, 3]])
    expect(toFlat(q.proba)).toEqual(toFlat(fitted.predictProba(query)))
    expect(toFlat(q.predicted)).toEqual(toFlat(fitted.predict(query)))
    const votes = toFlat(q.observed['query/votes'])
    const total = (row: number) => (votes[2 * row] as number) + (votes[2 * row + 1] as number)
    expect(toFlat(q.proba)).toEqual(votes.map((v, i) => v / total(Math.floor(i / 2))))
    expect(q.run.events.map((e) => (e.type === 'tensor' || e.type === 'message' ? e.type : e.type))).toEqual([
      'run',
      'message',
      'tensor',
      'end',
    ])
    const back = parseRun(exportRun(q.run))
    expect(toFlat(readChannel(back, K_CLASSIFIER_CHANNELS, 'query/neighbours').indices)).toEqual(toFlat(near.indices))

    // The input is read once for one search: a query reads it as often as one predict does, however much is asked of it.
    let reads = 0
    const row = [0, 0]
    Object.defineProperty(row, 0, {
      enumerable: true,
      get: () => {
        reads += 1
        return 0.4
      },
    })
    fitted.predict([row])
    const once = reads
    reads = 0
    const again = fitted.query([row])
    void [again.predicted, again.proba, again.predicted, again.observed['query/neighbours']]
    expect(reads).toBe(once)
  })

  it('gives radius neighbours as values and offsets, and no votes to a query with none', () => {
    const fitted = radiusNeighboursClassifier({ radius: 1.5, outlierLabel: -1 })
      .withObservables({ predict: 'all' })
      .fit(data)
    const q = fitted.query([...query, [50, 50]])
    const near = q.observed['query/neighbours']
    expect(toFlat(near.offsets)).toEqual([0, 4, 8, 8])
    expect(near.indices.shape).toEqual([8])
    expect(toFlat(q.observed['query/votes']).slice(4)).toEqual([0, 0])
    expect(toFlat(q.predicted)).toEqual([0, 1, -1])
    const r = radiusNeighboursRegressor({ radius: 1.5 }).withObservables({ predict: 'all' }).fit(data)
    const weights = r.query(query).observed['query/weights']
    expect([weights.dtype, weights.shape]).toEqual(['float64', [8]])
  })

  it('keeps the choice through with, and lets a fitted model change what a query records', () => {
    const chosen = kNeighboursRegressor({ nNeighbors: 2 }).withObservables({ predict: { 'query/weights': true } })
    const fitted = chosen.with({ nNeighbors: 3 }).fit(data)
    expect(Object.keys(fitted.query(query).observed)).toEqual(['query/weights'])
    expect(fitted.query(query).observed['query/weights'].shape).toEqual([2, 3])
    expect(fitted.withObservables({}).query(query).observed).toEqual({})
    expect(Object.keys((chosen.hyperSpace as DictSpace).spaces)).toEqual(['nNeighbors', 'weights', 'metric'])
  })
})

describe('the brute-force search', () => {
  /** The search as a full sort of each row by distance, then index (how the brute force searched before it selected). */
  const sortedRows = (all: readonly number[], rows: number, n: number, keep: (d: number) => boolean): number[][] =>
    Array.from({ length: rows }, (_, r) =>
      Array.from({ length: n }, (_, j) => j)
        .filter((j) => keep(all[r * n + j] ?? Number.NaN))
        .sort((p, q) => (all[r * n + p] ?? 0) - (all[r * n + q] ?? 0) || p - q),
    )
  const hitsOf = (all: readonly number[], n: number, rows: number[][]): NeighbourHits[] =>
    rows.map((indices, r) => ({ indices, distances: indices.map((j) => all[r * n + j] ?? 0) }))

  it('returns the head of each row sorted by distance then index, and the radius hits in that order', () => {
    // Rounded normals: many equal distances, so the order of ties is checked too.
    const points = round(mul(normal(key(21), [60, 2]), 1.5))
    const queries = round(mul(normal(key(22), [12, 2]), 1.5))
    for (const metric of ['euclidean', 'manhattan', 'chebyshev', 'cosine', 'hamming'] as const) {
      const index = neighbourIndex(points, { metric, algorithm: 'brute' })
      const all = toFlat(pairwiseDistances(queries, points, metric))
      const full = sortedRows(all, 12, 60, () => true)
      for (const k of [0, 1, 7, 60, 75, -3, 2.5])
        expect(index.nearest(queries, k), `${metric}, k = ${k}`).toEqual(
          hitsOf(
            all,
            60,
            full.map((row) => row.slice(0, k)),
          ),
        )
      for (const radius of [0, 1, 2.5])
        expect(index.within(queries, radius), `${metric}, radius ${radius}`).toEqual(
          hitsOf(
            all,
            60,
            sortedRows(all, 12, 60, (d) => d <= radius),
          ),
        )
    }
  })

  it('keeps the full sort of the rows when a distance is NaN', () => {
    // Near overflow the product of the norms is infinite and the cosine distance NaN.
    const points = [
      [1e200, 1e200],
      [1, 2],
      [3, 1],
      [1e200, -1e200],
      [0, 1],
    ]
    const queries = [
      [1e200, 1e200],
      [1, 1],
    ]
    const index = neighbourIndex(points, { metric: 'cosine', algorithm: 'brute' })
    const all = toFlat(pairwiseDistances(queries, points, 'cosine'))
    expect(all.some(Number.isNaN)).toBe(true)
    const full = sortedRows(all, 2, 5, () => true)
    expect(index.nearest(queries, 3)).toEqual(
      hitsOf(
        all,
        5,
        full.map((row) => row.slice(0, 3)),
      ),
    )
  })
})
