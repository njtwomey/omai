import { describe, expect, it } from 'vitest'
import {
  adjacencyMatrix,
  linkExamples,
  linkPredictionScores,
  splitEdges,
  stochasticBlockModel,
} from '../graph/index.ts'
import { rocAucScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { concat, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { graphAutoencoder, variationalGraphAutoencoder } from './graph-autoencoder.ts'

/** Four communities of 25 nodes, sparse: most pairs of one community share no neighbour. */
const communities = stochasticBlockModel(
  key(8),
  [25, 25, 25, 25],
  Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => (i === j ? 0.2 : 0.01))),
)
/** Two groups and no difference between them: an edge held out cannot be told from any other pair. */
const noStructure = (seed: number) =>
  stochasticBlockModel(
    key(seed),
    [30, 30],
    [
      [0.12, 0.12],
      [0.12, 0.12],
    ],
  )
const small = adjacencyMatrix(
  stochasticBlockModel(
    key(3),
    [10, 10],
    [
      [0.5, 0.05],
      [0.05, 0.5],
    ],
  ),
)

describe('link prediction on communities', () => {
  it('beats every neighbourhood score on edges none of them saw', () => {
    const split = splitEdges(key(0), communities, 0.15)
    const test = linkExamples(split.testPositive, split.testNegative)
    const x = adjacencyMatrix(split.train)
    const auc = variationalGraphAutoencoder({ latent: 8 })
      .fit({ x }, { key: key(0) })
      .score(test)
    expect(auc).toBeGreaterThan(0.75)
    const pairs = toArray(test.x) as [number, number][]
    for (const kind of ['common-neighbours', 'jaccard', 'adamic-adar', 'resource-allocation'] as const) {
      const { scores } = linkPredictionScores(split.train, pairs, { kind })
      expect(auc).toBeGreaterThan(rocAucScore(test.y, scores).estimate.value + 0.1)
    }
  })

  it('says nothing about held-out pairs of a graph with no structure, so none of them leaked into the fit', () => {
    let held = 0
    let trained = 0
    const seeds = 8
    for (let seed = 0; seed < seeds; seed++) {
      const fitted = graphAutoencoder({ validationFraction: 0.2, steps: 100 })
        .withObservables({ fit: 'all' })
        .fit({ x: adjacencyMatrix(noStructure(100 + seed)) }, { key: key(seed) })
      held += (toFlat(fitted.observed['gae/validation-auc'].values).at(-1) as number) / seeds
      trained += (toFlat(fitted.observed['gae/auc'].values).at(-1) as number) / seeds
    }
    expect(trained).toBeGreaterThan(0.9)
    expect(Math.abs(held - 0.5)).toBeLessThan(0.1)
  })
})

describe('graphAutoencoder', () => {
  it('records every step and agrees with its own scores on the held-out pairs', () => {
    const fitted = graphAutoencoder({ steps: 40, latent: 4, validationFraction: 0.2 })
      .withObservables({ fit: 'all' })
      .fit({ x: small })
    const o = fitted.observed
    const loss = toFlat(o['gae/loss'].values)
    expect(loss.length).toBe(40)
    expect(loss.at(-1)).toBeLessThan(loss[0] as number)
    const validation = fitted.validation as NonNullable<typeof fitted.validation>
    const x = toArray(small) as number[][]
    for (const [i, [u, v]] of (toArray(validation.x) as [number, number][]).entries())
      expect(x[u]?.[v]).toBe(toFlat(validation.y)[i])
    expect(toFlat(o['gae/validation-auc'].values).at(-1)).toBeCloseTo(fitted.score(validation), 12)
    const last = o['gae/probabilities'].values.at(-1) as Tensor
    expect(last.shape).toEqual([20, 20])
    expect(toFlat(last)).toEqual(toFlat(fitted.probabilities()))
    expect(toFlat(o['gae/embedding'].values.at(-1) as Tensor)).toEqual(toFlat(fitted.embedding))
  })

  it('seeks back to any step, resumes, and revives from its parameters', () => {
    for (const negatives of ['all', 'sampled'] as const) {
      const model = variationalGraphAutoencoder({ steps: 12, latent: 3, negatives })
      const session = model.session({ x: small }, { key: key(1) })
      session.advance({ steps: 8 })
      const early = toFlat(session.fittedAt(5).decisionFunction?.([[0, 1]]) as Tensor)
      const again = model.session({ x: small }, { key: key(1) })
      again.advance({ steps: 5 })
      expect(early).toEqual(toFlat(again.fittedAt(5).decisionFunction?.([[0, 1]]) as Tensor))
      const fitted = model.fit({ x: small }, { key: key(1) })
      expect(toFlat(model.revive(fitted.params).embedding)).toEqual(toFlat(fitted.embedding))
    }
  })

  it('answers a pair with the two vectors whose products make its logit', () => {
    const fitted = graphAutoencoder({ steps: 30, latent: 4 }).withObservables({ predict: 'all' }).fit({ x: small })
    const pairs = [
      [0, 1],
      [0, 15],
    ]
    const q = fitted.query(pairs)
    const ends = toArray(q.observed['query/ends']) as number[][][]
    expect(q.observed['query/ends'].shape).toEqual([2, 2, 4])
    const dots = ends.map(([a = [], b = []]) => a.reduce((s, v, k) => s + v * (b[k] as number), 0))
    for (const [i, d] of dots.entries()) {
      expect((toArray(q.observed['query/logits']) as number[])[i]).toBeCloseTo(d, 12)
      expect((toArray(q.predicted) as number[])[i]).toBeCloseTo(1 / (1 + Math.exp(-d)), 12)
    }
    expect(toArray(fitted.transform([15]))).toEqual([ends[1]?.[1]])
  })

  it('reads node features after the adjacency matrix', () => {
    const features = normal(key(5), [20, 3])
    const x = concat([small, features], 1) as Tensor
    const fitted = graphAutoencoder({ steps: 20, latent: 4 }).fit({ x })
    expect(fitted.embedding.shape).toEqual([20, 4])
    expect(fitted.nFeaturesIn).toBe(20)
  })

  it('refuses what it cannot read', () => {
    expect(() =>
      graphAutoencoder().fit({
        x: [
          [0, 1],
          [0, 0],
        ],
      }),
    ).toThrow(/undirected/)
    expect(() => graphAutoencoder().fit({ x: [[0, 1, 0]] })).toThrow(/adjacency/)
    expect(() =>
      graphAutoencoder().fit({
        x: [
          [0, 0],
          [0, 0],
        ],
      }),
    ).toThrow(/at least one edge/)
    expect(() => graphAutoencoder({ validationFraction: 1 })).toThrow(/validationFraction/)
    const fitted = graphAutoencoder({ steps: 2 }).fit({ x: small })
    expect(() => fitted.predict([0, 1])).toThrow(/pairs/)
    expect(() => fitted.predict([[0, 20]])).toThrow(/outside/)
  })
})
