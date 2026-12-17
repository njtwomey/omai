import { describe, expect, it } from 'vitest'
import { graphRecord, stackGraphs } from '../data/index.ts'
import { familyGraph } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { graphClassifier, graphLayers, graphPoolings, graphRegressor } from './graph-classification.ts'
import { crossValidate, stratifiedKFold } from './model-selection/index.ts'

const cycle = (n: number, from = 0): number[][] => Array.from({ length: n }, (_, i) => [from + i, from + ((i + 1) % n)])
/** One cycle of six nodes and two of three: every node of both has two neighbours. */
const oneCycle = graphRecord(cycle(6))
const twoCycles = graphRecord([...cycle(3), ...cycle(3, 3)])
const regular = {
  x: stackGraphs(Array.from({ length: 12 }, (_, i) => (i % 2 === 0 ? oneCycle : twoCycles))),
  y: Array.from({ length: 12 }, (_, i) => i % 2),
}
const families = Array.from({ length: 24 }, (_, i) =>
  familyGraph(key(i), i % 2 === 0 ? 'barabasiAlbert' : 'wattsStrogatz', 8 + (i % 5)),
)
const mixed = { x: stackGraphs(families), y: families.map((_, i) => i % 2) }

describe('graphClassifier', () => {
  it('cannot tell one cycle from two with the same input on every node, and can once nodes see walks', () => {
    const same = graphClassifier({ inputs: 'constant', epochs: 20 }).fit(regular)
    const [first, second] = toArray(same.predictProba(regular.x)) as number[][]
    expect(first?.[0]).toBeCloseTo(second?.[0] as number, 12)
    expect(same.score(regular)).toBe(0.5)
    const walks = graphClassifier({ inputs: 'random-walk', epochs: 20 }).fit(regular)
    expect(walks.score(regular)).toBe(1)
  })

  it('gives a graph the same answer alone, in a batch and with more padding', () => {
    const fitted = graphClassifier({ epochs: 3, hidden: 8 }).fit(mixed)
    const all = toArray(fitted.predictProba(mixed.x)) as number[][]
    for (const at of [0, 7, 23]) {
      const one = families[at] as (typeof families)[number]
      const alone = stackGraphs([one])
      const padded = stackGraphs([one], { nodes: 30 })
      for (const x of [alone, padded])
        for (const [k, p] of ((toArray(fitted.predictProba(x)) as number[][])[0] as number[]).entries())
          expect(p).toBeCloseTo(all[at]?.[k] as number, 10)
    }
  })

  it('learns two families of graphs with every message-passing layer', () => {
    for (const kind of graphLayers.names) {
      const fitted = graphClassifier({ layer: { kind }, epochs: 30, hidden: 8, batchSize: 8 }).fit(mixed)
      expect(fitted.score(mixed), kind).toBeGreaterThan(0.85)
    }
  })

  it('records the loss, the accuracy, the graph vectors and the node shares, step by step', () => {
    const model = graphClassifier({ epochs: 4, hidden: 5, batchSize: 8 }).withObservables({ fit: 'all' })
    const fitted = model.fit(mixed)
    // 24 graphs in batches of 8, four epochs.
    expect(toFlat(fitted.observed['graph/loss'].values)).toHaveLength(12)
    expect(toFlat(fitted.observed['graph/accuracy'].values).at(-1)).toBeCloseTo(fitted.score(mixed), 12)
    const embedding = fitted.observed['graph/embedding'].values.at(-1) as Tensor
    expect(embedding.shape).toEqual([24, 5])
    const shares = fitted.observed['graph/weights'].values.at(-1) as Tensor
    expect(shares.shape).toEqual([24, 12])
    // A sum counts every node once, and no padding.
    expect(toFlat(shares).reduce((a, b) => a + b, 0)).toBe(families.reduce((a, g) => a + g.nNodes, 0))
    const session = graphClassifier({ epochs: 4, hidden: 5, batchSize: 8 }).session(mixed)
    session.advance({ steps: 3 })
    expect(session.t).toBe(3)
    // Back to an earlier step, and on again from there, gives what the straight run gave.
    const two = toFlat(session.fittedAt(2).predictProba?.(mixed.x) as Tensor)
    const straight = graphClassifier({ epochs: 4, hidden: 5, batchSize: 8 }).session(mixed)
    straight.advance({ steps: 2 })
    expect(two).toEqual(toFlat(straight.fittedAt(2).predictProba?.(mixed.x) as Tensor))
  })

  it('answers a query with the vectors of the nodes and the graphs, and revives from its parameters', () => {
    const model = graphClassifier({ epochs: 3, hidden: 6, pooling: { kind: 'mean' } })
    const fitted = model.withObservables({ predict: 'all' }).fit(mixed)
    const q = fitted.query(mixed.x)
    expect(q.observed['query/nodes'].shape).toEqual([24, 12, 6])
    expect(q.observed['query/embedding'].shape).toEqual([24, 6])
    // The mean pooling gives every node of a graph the same share, one over its size.
    const shares = toArray(q.observed['query/weights']) as number[][]
    for (const [at, g] of families.entries()) expect(shares[at]?.[0]).toBeCloseTo(1 / g.nNodes, 12)
    const again = model.revive(fitted.params)
    expect(toFlat(again.predictProba(mixed.x))).toEqual(toFlat(fitted.predictProba(mixed.x)))
  })

  it('works under cross validation, whose rows are whole graphs', () => {
    const model = graphClassifier({ epochs: 20, hidden: 8, batchSize: 8 })
    const result = crossValidate(model, mixed, { cv: stratifiedKFold(3) })
    expect(result.testScores['score']).toHaveLength(3)
    expect(Math.min(...(result.testScores['score'] as readonly number[]))).toBeGreaterThan(0.5)
  })

  it('refuses inputs the graphs do not have and targets that are not one a graph', () => {
    expect(() => graphClassifier({ inputs: 'features' }).fit(mixed)).toThrow(/node features/)
    expect(() => graphClassifier().fit({ x: mixed.x, y: [0, 1] })).toThrow(/one target a graph/)
  })
})

describe('graphRegressor', () => {
  // Cycles of different sizes: every node has two neighbours, so only the number of nodes tells them apart.
  const sizes = Array.from({ length: 24 }, (_, i) => 3 + (i % 12))
  const data = { x: stackGraphs(sizes.map((n) => graphRecord(cycle(n)))), y: sizes }

  it('counts with a sum, and cannot with a mean or a maximum', () => {
    const score = (kind: string): number =>
      graphRegressor({ pooling: { kind }, inputs: 'constant', layers: 2, hidden: 8, epochs: 150 }).fit(data).score(data)
    expect(score('sum')).toBeGreaterThan(0.99)
    expect(score('mean')).toBeLessThan(0.01)
    expect(score('max')).toBeLessThan(0.01)
    expect(graphPoolings.names.slice(0, 3)).toEqual(['sum', 'mean', 'max'])
  })

  it('records the error in the units of the target', () => {
    const fitted = graphRegressor({ inputs: 'constant', hidden: 8, epochs: 5 })
      .withObservables({ fit: 'all' })
      .fit(data)
    const predictions = toFlat(fitted.observed['graph/predictions'].values.at(-1) as Tensor)
    expect(predictions).toEqual(toFlat(fitted.predict(data.x)))
    const squared = predictions.map((p, i) => (p - (sizes[i] as number)) ** 2).reduce((a, b) => a + b, 0)
    expect(toFlat(fitted.observed['graph/error'].values).at(-1)).toBeCloseTo(Math.sqrt(squared / 24), 10)
  })
})
