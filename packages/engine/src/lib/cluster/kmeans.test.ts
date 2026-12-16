import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { foldIn, key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { iterate, metricSeries, policies, recorder, runAlgorithm, stateFromJson, stateToJson } from '../trace/index.ts'
import { fuzzyCMeans } from './fuzzy.ts'
import {
  initialCentres,
  kMeans,
  kmeansPlusPlus,
  type LloydState,
  lloydAlgorithm,
  type MiniBatchState,
  miniBatchKMeans,
  miniBatchKMeansAlgorithm,
  nearestCentres,
} from './kmeans.ts'
import { bisectingKMeans, elkanKMeans } from './kmeans-variants.ts'
import { kMedoids } from './medoids.ts'

const { data } = generate(blobs, { key: key(3), knobs: { n: 90, centers: 3, clusterStd: 0.5 } })
const labelsTrue = toArray(data.y) as number[]
const ari = (labels: readonly number[]): number => adjustedRandScore(data.y, labels).estimate.value

describe('k-means core', () => {
  it('Lloyd from k-means++ recovers well-separated blobs and never raises the inertia', () => {
    const alg = lloydAlgorithm(data.x, initialCentres(data.x, 3, 'k-means++', key(0)))
    const inertias: number[] = []
    const result = runAlgorithm(
      {
        ...alg,
        step: (s, c) => {
          inertias.push(s.inertia)
          return alg.step(s, c)
        },
      },
      { maxSteps: 100, key: key(0) },
    )
    expect(ari(result.state.labels)).toBeGreaterThan(0.99)
    expect(result.status).toBe('converged')
    for (let t = 1; t < inertias.length; t++)
      expect(inertias[t] ?? 0).toBeLessThanOrEqual((inertias[t - 1] ?? 0) + 1e-9)
    expect(Object.keys(result.state)).not.toContain('history')
  })

  it('observes inertia, moved, centres and labels as its schema declares', () => {
    const alg = lloydAlgorithm(data.x, initialCentres(data.x, 3, 'random', key(1)))
    // Before the first step nothing has moved, so there is no value to report.
    expect(Object.keys(alg.observe?.(alg.init(key(0)), 0)?.metrics ?? {})).toEqual(['inertia'])
    const seen = alg.observe?.(alg.step(alg.init(key(0)), { key: key(0), t: 1 } as never), 1)
    expect(Object.keys(seen?.metrics ?? {})).toEqual(['inertia', 'moved'])
    expect(seen?.tensors?.['centres']?.shape).toEqual([3, 2])
    expect(seen?.tensors?.['labels']?.shape).toEqual([90])
    expect(Object.keys(alg.schema?.tensors ?? {})).toEqual(['centres', 'labels'])
    expect(Object.keys(alg.schema?.metrics ?? {})).toEqual(['inertia', 'moved'])
  })

  it('mini-batch k-means clusters the blobs', () => {
    const init = initialCentres(data.x, 3, 'k-means++', key(2))
    const result = runAlgorithm(miniBatchKMeansAlgorithm(data.x, init, 30), { maxSteps: 30, key: key(2) })
    expect(ari(result.state.labels)).toBeGreaterThan(0.9)
  })

  it('initial centres have the right shape, given centres pass through, and bad k throws', () => {
    for (const rule of ['k-means++', 'random'] as const) expect(initialCentres(data.x, 4, rule, key(5)).length).toBe(4)
    const given = [
      [0, 0],
      [1, 1],
    ]
    expect(initialCentres(data.x, 2, given, key(0))).toEqual(given)
    expect(() => initialCentres(data.x, 0, 'random', key(0))).toThrow()
  })

  it('nearestCentres labels each row by its closest centre', () => {
    const rows = [
      [0, 0],
      [10, 0],
      [9, 1],
    ]
    const { labels, inertia } = nearestCentres(rows, [
      [0, 0],
      [10, 0],
    ])
    expect(labels).toEqual([0, 1, 1])
    expect(inertia).toBeCloseTo(2, 12)
  })
})

describe('kmeansPlusPlus', () => {
  it('returns k rows of the data with their indices, deterministically per key', () => {
    const a = kmeansPlusPlus(data.x, 3, { key: key(7) })
    const b = kmeansPlusPlus(data.x, 3, { key: key(7) })
    expect(a).toEqual(b)
    expect(a.centres.length).toBe(3)
    const rows = toArray(data.x) as number[][]
    for (const [j, i] of a.indices.entries()) expect(a.centres[j]).toEqual(rows[i])
  })

  it('spreads the seeds: one per well-separated blob far more often than not', () => {
    let hits = 0
    for (let s = 0; s < 20; s++) {
      const { indices } = kmeansPlusPlus(data.x, 3, { key: key(s) })
      if (new Set(indices.map((i) => labelsTrue[i])).size === 3) hits++
    }
    expect(hits).toBeGreaterThanOrEqual(18)
  })

  it('k = n picks every distinct row and a bad k throws', () => {
    const x = [[0], [5], [9]]
    expect(kmeansPlusPlus(x, 3, { key: key(1) }).indices.toSorted()).toEqual([0, 1, 2])
    expect(() => kmeansPlusPlus(x, 4, { key: key(1) })).toThrow()
    expect(() => kmeansPlusPlus(x, 0, { key: key(1) })).toThrow()
  })
})

describe('kMeans and miniBatchKMeans estimators', () => {
  it('fit recovers the blobs; predict, transform and score agree with the centres', () => {
    const f = kMeans.with({ nClusters: 3, nInit: 3 }).fit(data, { key: key(1) })
    expect(ari(f.params.labels)).toBeGreaterThan(0.99)
    expect(toArray(f.predict(data.x))).toEqual(f.params.labels)
    const dist = f.transform(data.x)
    expect(dist.shape).toEqual([90, 3])
    const rows = toArray(dist) as number[][]
    expect(rows.map((r) => r.indexOf(Math.min(...r)))).toEqual(f.params.labels)
    expect(f.score(data)).toBeCloseTo(-f.params.inertia, 9)
    expect(f.featureNamesOut()).toEqual(['kmeans0', 'kmeans1', 'kmeans2'])
  })

  it('keeps the restart with the lowest inertia', () => {
    const many = kMeans.with({ nClusters: 5, nInit: 8 }).fit(data, { key: key(4) })
    const singles = Array.from(
      { length: 8 },
      (_, r) => kMeans.with({ nClusters: 5 }).fit(data, { key: foldIn(key(4), r) }).params.inertia,
    )
    expect(many.params.inertia).toBeCloseTo(Math.min(...singles), 9)
  })

  it('given centres run once and revive rebuilds the same verbs', () => {
    const init = [
      [-5, -5],
      [0, 0],
      [5, 5],
    ]
    const f = kMeans.with({ nClusters: 3, init, nInit: 10 }).fit(data)
    const again = kMeans.revive(f.params)
    expect(toArray(again.predict(data.x))).toEqual(toArray(f.predict(data.x)))
  })

  it('a session steps the fit and fittedAt gives the model so far', () => {
    const s = kMeans.with({ nClusters: 3 }).session(data, { key: key(2), logs: 'all' })
    s.advance({ steps: 1 })
    expect((s.probe(1, 'model/assignments') as number[]).length).toBe(90)
    expect(s.fittedAt(1).params.centres.length).toBe(3)
  })

  it('mini-batch k-means clusters the blobs', () => {
    const f = miniBatchKMeans.with({ nClusters: 3, batchSize: 30, maxIter: 40 }).fit(data, { key: key(2) })
    expect(ari(f.params.labels)).toBeGreaterThan(0.9)
    expect((toArray(f.transform(data.x)) as number[][])[0]?.length).toBe(3)
  })
})

describe('Lloyd iterations on unstructured points', () => {
  // Unstructured points, so that Lloyd takes many steps to settle.
  const cloud = normal(key(9), [150, 2])

  it('never raises the inertia, and settles where each centre is the mean of its rows and each row is at its nearest centre', () => {
    const init = initialCentres(cloud, 6, 'k-means++', key(1))
    const run = Array.from(iterate(lloydAlgorithm(cloud, init, { tol: 0 }), { maxSteps: 100 }))
    const states = run.map((s) => s.state as LloydState)
    expect(run[run.length - 1]?.status).toBe('converged')
    for (let i = 1; i < states.length; i++) {
      expect((states[i] as LloydState).inertia).toBeLessThanOrEqual((states[i - 1] as LloydState).inertia + 1e-12)
    }
    const { centres, labels, inertia } = states[states.length - 1] as LloydState
    const rows = toArray(cloud) as number[][]
    expect(nearestCentres(cloud, centres).labels).toEqual(labels)
    expect(nearestCentres(cloud, centres).inertia).toBeCloseTo(inertia, 9)
    for (const [j, c] of centres.entries()) {
      const mine = rows.filter((_, i) => labels[i] === j)
      for (const [d, v] of c.entries()) {
        expect(v).toBeCloseTo(mine.reduce((s, r) => s + (r[d] ?? 0), 0) / mine.length, 9)
      }
    }
  })

  it('the fit with three restarts is no worse than the fit with one', () => {
    const many = kMeans.with({ nClusters: 6, nInit: 3 }).fit({ x: cloud })
    const once = kMeans.with({ nClusters: 6, nInit: 1 }).fit({ x: cloud })
    const inertiaOf = (f: { params: unknown }): number =>
      nearestCentres(cloud, (f.params as { centres: number[][] }).centres).inertia
    expect(inertiaOf(many)).toBeLessThanOrEqual(inertiaOf(once) + 1e-9)
  })
})

describe('mini-batch k-means', () => {
  /** Three blobs of normal points, the first two overlapping. */
  const g = toFlat(normal(key(3), [90, 3]))
  const X = Array.from({ length: 90 }, (_, i) => {
    const c = i % 3
    return [3 * c + 0.9 * (g[3 * i] ?? 0), (c === 1 ? 2 : -1) + 0.9 * (g[3 * i + 1] ?? 0), 0.5 * (g[3 * i + 2] ?? 0)]
  })
  const init = [
    [0, 0, 0],
    [3, 2, 0],
    [6, -1, 0],
  ]

  it.each([20, 1, 90, 500, 7.9])(
    'with a batch of %s the labels are those of the centres, the counts only grow and the run completes',
    (batch) => {
      const states = Array.from(iterate(miniBatchKMeansAlgorithm(X, init, batch), { maxSteps: 25 }))
      expect(states.length).toBeGreaterThan(1)
      let counts = [0, 0, 0]
      for (const s of states) {
        const st = s.state as MiniBatchState
        expect(nearestCentres(X, st.centres).labels).toEqual(st.labels)
        for (const [j, c] of st.counts.entries()) expect(c).toBeGreaterThanOrEqual(counts[j] as number)
        counts = [...st.counts]
      }
      expect(counts.reduce((a, b) => a + b, 0)).toBeGreaterThan(0)
    },
  )

  it('a batch as large as the data, and one larger, take the same steps', () => {
    const run = (batch: number): unknown[] =>
      Array.from(iterate(miniBatchKMeansAlgorithm(X, init, batch), { maxSteps: 25 }), (s) =>
        stateToJson(s.state as never),
      )
    expect(run(500)).toEqual(run(90))
  })

  it('the centres move to the blobs: the final inertia is far below the start', () => {
    const states = Array.from(
      iterate(miniBatchKMeansAlgorithm(X, init, 20), { maxSteps: 25 }),
      (s) => s.state as MiniBatchState,
    )
    const first = (states[0] as MiniBatchState).inertia
    const last = (states[states.length - 1] as MiniBatchState).inertia
    expect(last).toBeLessThan(first)
  })

  it('the estimator predicts the nearest centre, and scores a table by minus its inertia', () => {
    const est = miniBatchKMeans.with({ nClusters: 3, batchSize: 16, maxIter: 20, nInit: 3 })
    const f = est.fit({ x: X }, { key: key(2) })
    const { centres } = f.params as unknown as { centres: number[][] }
    const fresh = normal(key(9), [30, 3])
    expect(Array.from(toFlat(f.predict(fresh)))).toEqual(nearestCentres(fresh, centres).labels)
    expect(f.score?.({ x: fresh })).toBeCloseTo(-nearestCentres(fresh, centres).inertia, 9)
  })

  it('a session run to its end gives the fit of the same key', () => {
    const est = miniBatchKMeans.with({ nClusters: 3, batchSize: 16, maxIter: 12 })
    const s = est.session({ x: X }, { key: key(4), mode: 'eager' })
    s.advance({ steps: 12 })
    expect(stateToJson(s.fittedAt(12).params as never)).toEqual(
      stateToJson(est.fit({ x: X }, { key: key(4) }).params as never),
    )
  })
})

describe("mini-batch k-means assigning only the batch (assign: 'batch')", () => {
  const cloud = normal(key(11), [120, 3])
  const init = initialCentres(cloud, 4, 'k-means++', key(1))
  const batches = 15
  const every = (): ReturnType<typeof miniBatchKMeansAlgorithm> => miniBatchKMeansAlgorithm(cloud, init, 20)
  const lazy = (): ReturnType<typeof miniBatchKMeansAlgorithm> =>
    miniBatchKMeansAlgorithm(cloud, init, 20, { assign: 'batch', batches })

  it('moves the centres exactly as assigning every row does, and keeps the labels and the inertia from the last batch on', () => {
    const a = [...iterate(every(), { maxSteps: batches })]
    const b = [...iterate(lazy(), { maxSteps: batches })]
    expect(b).toHaveLength(a.length)
    for (const [t, step] of a.entries()) {
      expect(b[t]?.state.centres, `centres at ${t}`).toEqual(step.state.centres)
      expect(b[t]?.state.counts, `counts at ${t}`).toEqual(step.state.counts)
      expect(b[t]?.state.moved, `moved at ${t}`).toEqual(step.state.moved)
    }
    expect(b[3]?.state.labels).toEqual([])
    expect(b[3]?.state.inertia).toBeNaN()
    expect(b.at(-1)?.state).toEqual(a.at(-1)?.state)
    const kept = b[3]?.state
    expect(stateFromJson(stateToJson(kept))).toEqual(kept)
  })

  it('records the same observations: the inertia, the movement, the centres and the labels of all rows at every step', () => {
    const observed = (alg: ReturnType<typeof every>) => {
      const rec = recorder()
      runAlgorithm(alg, { maxSteps: batches, tracer: rec, policy: policies.teaching })
      return rec.run().events.filter((e) => e.type === 'metric' || e.type === 'tensor')
    }
    const expected = observed(every())
    expect(expected.length).toBeGreaterThan(batches)
    expect(observed(lazy())).toEqual(expected)
  })

  it('fits the same through the estimator, with restarts and without, and a session reads the same fit', () => {
    for (const nInit of [1, 3]) {
      const hyper = { nClusters: 4, batchSize: 16, maxIter: 20, nInit }
      const a = miniBatchKMeans.with(hyper).fit({ x: cloud }, { key: key(2) })
      const b = miniBatchKMeans.with({ ...hyper, assign: 'batch' }).fit({ x: cloud }, { key: key(2) })
      expect(b.params, `nInit ${nInit}`).toEqual(a.params)
    }
    const run = (assign: 'all' | 'batch') => {
      const s = miniBatchKMeans
        .with({ nClusters: 4, batchSize: 16, maxIter: 8, assign })
        .session({ x: cloud }, { key: key(4), logs: 'all' })
      s.advance({ steps: 8 })
      return { fitted: s.fittedAt(8).params, inertia: metricSeries(s.run(), 'solver/inertia').values }
    }
    expect(run('batch')).toEqual(run('all'))
  })
})

describe('the number of clusters is not capped at 20', () => {
  const { data: wide } = generate(blobs, { key: key(5), knobs: { n: 240, centers: 4, clusterStd: 1 } })

  it('lets the k-means family take hundreds of clusters, as acoustic units and codebooks do', () => {
    const fit = kMeans.with({ nClusters: 120 }).fit(wide)
    expect(fit.params.centres).toHaveLength(120)
    expect(miniBatchKMeans.with({ nClusters: 60, batchSize: 64, maxIter: 5 }).fit(wide).params.centres).toHaveLength(60)
    expect(bisectingKMeans.with({ nClusters: 25 }).fit(wide).params.centres).toHaveLength(25)
    expect(elkanKMeans.with({ nClusters: 30 }).fit(wide).params.centres).toHaveLength(30)
    expect(kMedoids.with({ nClusters: 25 }).fit(wide).params.medoidIndices).toHaveLength(25)
    expect(fuzzyCMeans.with({ nClusters: 25 }).fit(wide).params.centres).toHaveLength(25)
  })

  it('has zero inertia when every point is its own cluster, and less inertia with more clusters', () => {
    const points = { x: Array.from({ length: 40 }, (_, i) => [i * 1.5, (i * i) % 7]) }
    expect(kMeans.with({ nClusters: 40 }).fit(points).params.inertia).toBeCloseTo(0, 10)
    const inertia = (k: number): number => kMeans.with({ nClusters: k, nInit: 3 }).fit(wide).params.inertia
    expect(inertia(40)).toBeLessThan(inertia(25))
    expect(inertia(25)).toBeLessThan(inertia(10))
  })

  it('still refuses a number outside the space: zero, a fraction, and more than the space allows', () => {
    for (const k of [0, 2.5, 100_000]) expect(() => kMeans.with({ nClusters: k }).fit(wide)).toThrow()
  })

  it("still refuses more clusters than there are rows, with the algorithm's own message", () => {
    expect(() => kMeans.with({ nClusters: 500 }).fit(wide)).toThrow(/nClusters must be in 1\.\.240/)
  })
})
