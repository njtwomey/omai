import { describe, expect, it } from 'vitest'
import { adjacencyMatrix, graph } from '../graph/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { hyperbolicEmbedding, node2vec } from './estimators.ts'
import { node2vecEmbedding } from './graph-embedding.ts'
import { poincareEmbedding } from './hyperbolic.ts'

const ring = graph([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 0],
])
const adjacency = adjacencyMatrix(ring)
const isA: [number, number][] = [
  [1, 0],
  [2, 0],
  [3, 1],
  [4, 1],
  [5, 2],
  [6, 2],
]

describe('node2vec', () => {
  const options = { dimension: 4, walksPerNode: 2, length: 8, window: 2 }

  it('gives the vectors of node2vecEmbedding on the graph of the adjacency matrix', () => {
    const plain = node2vecEmbedding(ring, options, key(3))
    const estimator = node2vec(options)
    const fitted = estimator.fit({ x: adjacency }, { key: key(3) })
    expect(fitted.params.embedding).toEqual(toArray(plain.vectors as never))
    expect(fitted.params.loss).toBe(plain.loss)
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toArray(revived.transform([2, 0]))).toEqual([fitted.params.embedding[2], fitted.params.embedding[0]])
    expect(() => fitted.transform([6])).toThrow(/outside/)
  })

  it('records the loss, the rate and the change of every step, when asked', () => {
    const fitted = node2vec(options).withObservables({ fit: 'all' }).fit({ x: adjacency })
    const loss = fitted.observed['solver/loss']
    expect(toFlat(loss.values).length).toBeGreaterThan(0)
    // The rate is also known before the first step.
    expect(toFlat(fitted.observed['solver/lr'].values)).toHaveLength(toFlat(loss.values).length + 1)
    expect(toFlat(fitted.observed['solver/change'].values)).toHaveLength(toFlat(loss.values).length)
  })
})

describe('hyperbolicEmbedding', () => {
  const options = { dimension: 2, epochs: 4, rate: 0.1, negatives: 3 }

  it('gives the points and losses of poincareEmbedding, and records them epoch by epoch', () => {
    const plain = poincareEmbedding(isA, 7, options, key(1))
    const fitted = hyperbolicEmbedding(options)
      .withObservables({ fit: 'all' })
      .fit({ x: isA }, { key: key(1) })
    expect(fitted.params.embedding).toEqual(toArray(plain.embedding as never))
    expect(fitted.params.loss).toEqual(plain.loss)
    expect(toFlat(fitted.observed['solver/loss'].values)).toEqual(plain.loss)
    expect(toFlat(fitted.observed['solver/embedding'].values.at(-1) as never)).toEqual(toFlat(plain.embedding as never))
    expect(toArray(fitted.transform([6]))).toEqual([fitted.params.embedding[6]])
  })
})
