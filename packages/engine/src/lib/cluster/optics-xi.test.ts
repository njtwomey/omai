import { describe, expect, it } from 'vitest'
import { adjustedRandScore } from '../metrics/index.ts'
import { type Key, key, normal, split } from '../random/index.ts'
import { add, arange, concat, mul, toFlat } from '../tensor/index.ts'
import { observedRun } from '../trace/index.ts'
import { optics, opticsOrdering } from './density.ts'
import { opticsXiAlgorithm, opticsXiChannels } from './optics-xi.ts'

// Two blobs of different densities: no one radius reads both.
const [first, second] = split(key(3), 2) as [Key, Key]
const tight = mul(normal(first, [40, 2]), 0.1)
const loose = add(mul(normal(second, [40, 2]), 0.8), 8)
const x = concat([tight, loose], 0)
const truth = toFlat(arange(0, 80)).map((i) => (i < 40 ? 0 : 1))

describe('OPTICS xi', () => {
  it('separates blobs of different densities without a radius', () => {
    const f = optics.with({ minSamples: 8, clusterMethod: 'xi', xi: 0.2, minClusterSize: 20 }).fit({ x })
    const labelled = f.params.labels.flatMap((l, i) => (l < 0 ? [] : [i]))
    expect(labelled.length).toBeGreaterThan(65)
    expect(
      adjustedRandScore(
        labelled.map((i) => truth[i] as number),
        labelled.map((i) => f.params.labels[i] as number),
      ).estimate.value,
    ).toBeGreaterThan(0.95)
    expect(f.params.clusters.length).toBeGreaterThanOrEqual(2)
    expect(
      toFlat(
        f.predict([
          [0, 0],
          [8, 8],
        ]),
      ),
    ).toEqual([f.params.labels[0], f.params.labels[40]])
  })

  it('finds clusters as the scan passes the steep areas, and as the ordering grows', () => {
    const o = opticsOrdering(x, { minSamples: 8 })
    const run = observedRun(
      opticsXiAlgorithm(o, { xi: 0.2, minSamples: 8, minClusterSize: 20 }),
      opticsXiChannels,
      { clusters: true },
      {
        maxSteps: 200,
      },
    )
    expect(run.status).toBe('completed')
    const found = toFlat(run.observed.clusters.values)
    expect(found[0]).toBe(0)
    expect(found.at(-1) as number).toBeGreaterThanOrEqual(2)
    const fit = optics
      .with({ minSamples: 8, clusterMethod: 'xi', xi: 0.2, minClusterSize: 20 })
      .withObservables({ fit: { 'solver/labels': true, 'solver/clusters': true } })
      .fit({ x })
    const clusters = toFlat(fit.observed['solver/clusters'].values)
    expect(clusters).toHaveLength(81)
    expect(clusters[10]).toBe(0)
    expect(clusters.at(-1)).toBeGreaterThanOrEqual(2)
  })
})
