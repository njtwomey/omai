/**
 * Every embedding, held to the channels it lists (`testing/channels.ts`): one row per model.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import {
  arange,
  div,
  equal,
  exp,
  expandDims,
  greater,
  log,
  min,
  mul,
  neg,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  toArray,
  toFlat,
  where,
} from '../tensor/index.ts'
import * as manifold from './index.ts'

const x = toArray(normal(key(1), [24, 3])) as number[][]
const queries = [...(toArray(normal(key(2), [4, 3])) as number[][]), x[3] as number[]]

const row = (name: string, make: () => unknown): ChannelRow => ({ name, make, data: { x }, queries })

const ROWS: readonly ChannelRow[] = [
  row('diffusionMap', () => manifold.diffusionMap()),
  row('isomap', () => manifold.isomap({ nNeighbors: 6 })),
  row('locallyLinearEmbedding', () => manifold.locallyLinearEmbedding({ nNeighbors: 6 })),
  row('mds', () => manifold.mds.with({ maxIter: 8 })),
  row('pacmap', () => manifold.pacmap.with({ nNeighbors: 4, phases: [3, 3, 4] })),
  row('selfOrganisingMap', () => manifold.selfOrganisingMap.with({ rows: 3, cols: 3, epochs: 4 })),
  row('spectralEmbedding', () => manifold.spectralEmbedding({ nNeighbors: 8 })),
  row('trimap', () => manifold.trimap.with({ nInliers: 4, nOutliers: 2, nRandom: 2, nIters: 12 })),
  row('tsne', () => manifold.tsne.with({ perplexity: 5, maxIter: 60, exaggerationIter: 10 })),
  row('umap', () => manifold.umap.with({ nNeighbors: 5, nEpochs: 10 })),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = manifold as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('manifold').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm'),
  )
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})

describe('what places a new row', () => {
  it('is the weighted mean of the embeddings of the neighbours the query reports', () => {
    const fitted = manifold.isomap({ nNeighbors: 6 }).withObservables({ predict: 'all' }).fit({ x })
    const q = fitted.query(queries)
    const ids = toArray(q.observed['query/neighbours'] as Tensor<'int32'>) as number[][]
    const weights = toArray(q.observed['query/weights'] as Tensor) as number[][]
    const embedding = fitted.params.embedding
    const rebuilt = ids.map((near, i) =>
      (embedding[0] as number[]).map((_, c) =>
        near.reduce((s, j, r) => s + (weights[i]?.[r] ?? 0) * (embedding[j]?.[c] ?? 0), 0),
      ),
    )
    const placed = toArray(q.transformed) as number[][]
    for (const [i, r] of placed.entries())
      expect(rebuilt[i]).toEqual(r.map((v) => expect.closeTo(v, 12) as unknown as number))
    // The last query is a training row: all of its weight is on that row, whose embedding it takes.
    expect(weights[4]).toEqual([1, 0, 0, 0, 0])
    expect(placed[4]).toEqual(embedding[3])
  })

  it('has the best-matching unit of a map as the nearest node', () => {
    const fitted = manifold.selfOrganisingMap
      .with({ rows: 3, cols: 3, epochs: 4 })
      .withObservables({ predict: 'all' })
      .fit({ x })
    const q = fitted.query(queries)
    const distances = toArray(q.observed['query/distances'] as Tensor) as number[][]
    expect(toFlat(q.predicted)).toEqual(distances.map((r) => r.indexOf(Math.min(...r))))
    expect(toArray(q.transformed)).toEqual(toFlat(q.predicted).map((u) => [Math.floor(u / 3), u % 3]))
  })
})

describe('the scales of a neighbour graph', () => {
  // The squared distances between the rows, and each row's from itself set aside.
  const squared = sum(square(sub(expandDims(x, 1), expandDims(x, 0))), 2)
  const own = equal(expandDims(arange(x.length), 1), arange(x.length))

  it('give every row of t-SNE the perplexity asked for', () => {
    const fitted = manifold.tsne
      .with({ perplexity: 5, maxIter: 50, exaggerationIter: 10 })
      .withObservables({ fit: { 'solver/bandwidth': true } })
      .fit({ x })
    const sigma = fitted.observed['solver/bandwidth']
    const logits = where(own, -1e30, neg(mul(squared, expandDims(div(1, mul(square(sigma), 2)), 1))))
    const p = softmax(logits, 1)
    const entropy = neg(sum(where(greater(p, 0), mul(p, log(p)), 0), 1))
    for (const v of toFlat(exp(entropy)) as number[]) expect(v).toBeCloseTo(5, 3)
  })

  it('are those of the fuzzy simplicial set for UMAP, rho the nearest neighbour', () => {
    const fitted = manifold.umap
      .with({ nNeighbors: 6, nEpochs: 10 })
      .withObservables({ fit: { 'solver/sigma': true, 'solver/rho': true } })
      .fit({ x })
    const set = manifold.fuzzySimplicialSet(x, 6)
    expect(toFlat(fitted.observed['solver/sigma'])).toEqual(set.sigmas)
    const nearest = toFlat(sqrt(min(where(own, 1e30, squared), 1))) as number[]
    for (const [i, v] of (toFlat(fitted.observed['solver/rho']) as number[]).entries())
      expect(v).toBeCloseTo(nearest[i] as number, 10)
  })
})
