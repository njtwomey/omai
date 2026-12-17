/**
 * A state that leaves the finite numbers ends the run `diverged` (observability audit C-F01, C-B3): the clusterers that
 * read only their stop test or their count ended `converged` or `completed` with an infinite or NaN objective on the
 * tape. The failure fixtures are the rows of the observability table of the domain (the points scaled by 1e200).
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-cluster-cases.ts'
import { key } from '../random/index.ts'
import { type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'
import {
  affinityPropagationAlgorithm,
  agglomerativeAlgorithm,
  agglomerativeClustering,
  birchAlgorithm,
  bisectingKMeans,
  hdbscanAlgorithm,
  hdbscanEstimator,
  kernelKMeansAlgorithm,
  miniBatchKMeansAlgorithm,
} from './index.ts'

const failure = (id: string) => {
  const c = cases.find((x) => x.id === id)
  const made = c?.failure?.make()
  if (c === undefined || made === undefined) throw new Error(`${id} has no failure fixture`)
  return { steps: c.steps, made }
}

// The row and the step at which its run now ends.
const rows = [
  ['lloydAlgorithm', 0],
  ['miniBatchKMeansAlgorithm', 0],
  ['pamAlgorithm', 2],
  // Every sample's cost overflows: it draws all of its five samples first.
  ['claraAlgorithm', 5],
  ['agglomerativeAlgorithm', 11],
  ['kMeans', 0],
  ['miniBatchKMeans', 0],
  ['elkanKMeans', 0],
  ['copKMeans', 0],
  ['fuzzyCMeans', 0],
  ['kMedoids', 2],
  ['hdbscanEstimator', undefined],
] as const

const ended = (f: { readonly run: { readonly events: readonly unknown[] } }) => (f.run.events.at(-1) as EndEvent).status

const huge = [
  [0, 0],
  [1, 0],
  [0, 1],
  [6, 4],
  [7, 4],
  [6, 5],
].map((r) => r.map((v) => v * 1e200))

describe('clustering whose objective leaves the finite numbers ends diverged', () => {
  it.each(rows)('%s', (id, at) => {
    const { steps, made } = failure(id)
    const rec = recorder()
    const result = runAlgorithm(made, { maxSteps: steps, seed: 0, tracer: rec })
    expect(result.status).toBe('diverged')
    if (at !== undefined) expect(result.steps).toBe(at)
    expect(rec.run().events.at(-1) as EndEvent).toMatchObject({
      type: 'end',
      status: 'diverged',
      reason: 'objective or state not finite',
    })
  })

  it('CLARA records the cost of its first sample, not the starting value', () => {
    const { made } = failure('claraAlgorithm')
    expect(runAlgorithm(made, { maxSteps: 5, seed: 0 }).state).toMatchObject({ cost: Number.POSITIVE_INFINITY })
  })

  it('lazy mini-batch k-means, which keeps no inertia, is caught by how far its centres moved', () => {
    const alg = miniBatchKMeansAlgorithm(huge, [huge[0] as number[], huge[3] as number[]], 3, {
      assign: 'batch',
      batches: 10,
    })
    expect(runAlgorithm(alg, { maxSteps: 10, seed: 0 }).status).toBe('diverged')
  })

  it('kernel k-means with a Gram matrix that overflows, and bisecting k-means', () => {
    const gram = [Number.POSITIVE_INFINITY, 0, 0, Number.POSITIVE_INFINITY]
    expect(runAlgorithm(kernelKMeansAlgorithm(gram, 2, [0, 1], 2), { maxSteps: 5 }).status).toBe('diverged')
    expect(ended(bisectingKMeans.with({ nClusters: 2 }).fit({ x: huge }, { key: key(0), logs: 'all' }))).toBe(
      'diverged',
    )
  })

  it('affinity propagation on similarities that overflow, and BIRCH on sums of squares that do', () => {
    const similarities = huge.flatMap((a) => huge.map((b) => -(Math.hypot(...a.map((v, q) => v - (b[q] ?? 0))) ** 2)))
    const exemplars = affinityPropagationAlgorithm(similarities, huge.length)
    expect(runAlgorithm(exemplars, { maxSteps: 30 }).status).toBe('diverged')
    expect(runAlgorithm(birchAlgorithm(huge), { maxSteps: 30 }).status).toBe('diverged')
  })

  it('the trees keep the labels of every row', () => {
    for (const est of [agglomerativeClustering.with({ nClusters: 2 }), hdbscanEstimator.with({ minClusterSize: 2 })]) {
      const f = est.fit({ x: huge }, { logs: 'all' })
      expect(ended(f)).toBe('diverged')
      expect(f.params.labels).toHaveLength(6)
    }
  })

  it('an infinite entry of a precomputed matrix says two rows are not joined: the tree ends as it did', () => {
    const inf = Number.POSITIVE_INFINITY
    const d = [
      [0, 1, inf, inf],
      [1, 0, inf, inf],
      [inf, inf, 0, 1],
      [inf, inf, 1, 0],
    ]
    const tree = agglomerativeAlgorithm(d, { linkage: 'single', metric: 'precomputed' })
    expect(runAlgorithm(tree, { maxSteps: 10 }).status).toBe('completed')
    const density = hdbscanAlgorithm(d, { minClusterSize: 2, metric: 'precomputed' })
    expect(runAlgorithm(density, { maxSteps: 40 }).status).toBe('completed')
  })
})
