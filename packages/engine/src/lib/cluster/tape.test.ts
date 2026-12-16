/** What the clusterers and the choices of k write to the tape: the values their stop tests read, and one step per k. */

import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import { type EndEvent, type MetricEvent, recorder, runAlgorithm } from '../trace/index.ts'
import {
  affinityPropagationAlgorithm,
  clusterwiseStability,
  gapStatistic,
  kernelKMeansAlgorithm,
  kmeansElbow,
  meanShiftAlgorithm,
  pamAlgorithm,
  stabilityIndex,
} from './index.ts'

const x = toArray(generate(blobs, { key: key(2), knobs: { n: 30, centers: 3, clusterStd: 0.6 } }).data.x) as number[][]

const series = (rec: ReturnType<typeof recorder>, name: string): number[] =>
  rec
    .run()
    .events.filter((e): e is MetricEvent => e.type === 'metric' && e.name === name)
    .map((e) => e.value)

const endOf = (rec: ReturnType<typeof recorder>): EndEvent => rec.run().events.at(-1) as EndEvent

describe('the choices of k write one step per candidate', () => {
  it('kmeansElbow records the inertia it returns', () => {
    const rec = recorder()
    const out = kmeansElbow(x, [1, 2, 3], key(0), 1, { tracer: rec })
    expect(series(rec, 'inertia')).toEqual(out.inertia)
    expect(series(rec, 'k')).toEqual([1, 2, 3])
    expect(endOf(rec)).toMatchObject({ status: 'completed', reason: 'every point of the grid is fitted (3)' })
  })

  it('gapStatistic, stabilityIndex and clusterwiseStability record what they return', () => {
    const gap = recorder()
    const g = gapStatistic(x, [1, 2], key(0), { references: 2, nInit: 1, tracer: gap })
    expect(series(gap, 'gap')).toEqual(g.gap)
    const stable = recorder()
    const s = stabilityIndex(x, [2, 3], key(0), { pairs: 2, nInit: 1, tracer: stable })
    expect(series(stable, 'stability')).toEqual(s.stability)
    const each = recorder()
    const c = clusterwiseStability(x, (rows) => rows.map((r) => ((r[0] ?? 0) > 0 ? 1 : 0)), {
      key: key(0),
      reps: 3,
      tracer: each,
    })
    expect(series(each, 'jaccard')).toEqual(c.jaccard)
  })

  it('records nothing without a tracer', () => {
    expect(kmeansElbow(x, [2], key(0), 1).inertia).toHaveLength(1)
  })
})

describe('the value each stop test reads is on the tape', () => {
  it('kernel k-means counts the rows that changed cluster, and stops at none', () => {
    const rec = recorder()
    const gram = x.flatMap((a) =>
      x.map((b) => Math.exp(-(((a[0] ?? 0) - (b[0] ?? 0)) ** 2 + ((a[1] ?? 0) - (b[1] ?? 0)) ** 2) / 8)),
    )
    const start = x.map((_, i) => i % 3)
    const run = runAlgorithm(kernelKMeansAlgorithm(gram, x.length, start, 3), { maxSteps: 50, tracer: rec })
    expect(run.status).toBe('converged')
    expect(series(rec, 'moved').at(-1)).toBe(0)
  })

  it('PAM logs how far the last round of exchanges lowered the cost: zero where it stops', () => {
    const rec = recorder()
    const run = runAlgorithm(pamAlgorithm(x, { nClusters: 3 }), { maxSteps: 50, tracer: rec })
    expect(run.status).toBe('converged')
    const improvement = series(rec, 'improvement')
    expect(improvement.at(-1)).toBe(0)
    expect(improvement.every((v) => v >= 0)).toBe(true)
  })

  it('mean shift logs the farthest move of a seed', () => {
    const rec = recorder()
    runAlgorithm(meanShiftAlgorithm(x, undefined, 2), { maxSteps: 100, tracer: rec })
    expect(series(rec, 'shift').at(-1)).toBeLessThan(1e-3 * 2)
  })

  it('affinity propagation logs its net similarity and the largest change of a message', () => {
    const rec = recorder()
    const similarities = x.flatMap((a) =>
      x.map((b) => -(((a[0] ?? 0) - (b[0] ?? 0)) ** 2 + ((a[1] ?? 0) - (b[1] ?? 0)) ** 2)),
    )
    // A row's similarity to itself is the preference: low enough here for a few clusters.
    for (let i = 0; i < x.length; i++) similarities[i * x.length + i] = -20
    const alg = affinityPropagationAlgorithm(similarities, x.length, { damping: 0.7 })
    const run = runAlgorithm(alg, { maxSteps: 200, tracer: rec })
    expect(series(rec, 'netSimilarity').at(-1)).toBeLessThan(0)
    expect(series(rec, 'change')).toHaveLength(run.steps)
  })
})
