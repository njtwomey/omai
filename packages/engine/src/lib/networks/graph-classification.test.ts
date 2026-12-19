import { describe, expect, it } from 'vitest'
import { generate, graphRecord, stackGraphs } from '../data/index.ts'
import { familyGraph, motifGraphs } from '../datasets/index.ts'
import { crossValidate, stratifiedKFold } from '../learn/model-selection/index.ts'
import { key, normal, permutation, uniform } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { graphClassifier, graphLayers, graphPoolings, graphRegressor } from './graph-classification.ts'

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

/**
 * Graphs without edges in which one node is marked: features [marked, sign], a random sign on every node, and the class
 * is the sign of the marked one.
 */
const needles = Array.from({ length: 48 }, (_, i) => {
  const at = i % 10
  const signs = toFlat(uniform(key(500 + i), [10])).map((u) => (u < 0.5 ? -1 : 1))
  signs[at] = i % 2 === 0 ? -1 : 1
  const features = signs.map((s, v) => [v === at ? 1 : 0, s])
  return { graph: graphRecord([], { nNodes: 10, nodeFeatures: features }), at }
})
const marked = { x: stackGraphs(needles.map((n) => n.graph)), y: needles.map((_, i) => i % 2) }

/** Two or three cliques joined by single edges, the features a noisy mark of each node's clique. */
const communityGraphs = Array.from({ length: 24 }, (_, i) => {
  const k = i % 2 === 0 ? 2 : 3
  const size = 12 / k
  const edges: number[][] = []
  for (let c = 0; c < k; c++)
    for (let a = 0; a < size; a++) for (let b = a + 1; b < size; b++) edges.push([c * size + a, c * size + b])
  for (let c = 0; c + 1 < k; c++) edges.push([c * size + (i % size), (c + 1) * size])
  const noise = toArray(normal(key(100 + i), [12, 4])) as number[][]
  const order = toFlat(permutation(key(200 + i), 4))
  const features = noise.map((r, v) => r.map((z, j) => 0.3 * z + (j === order[Math.floor(v / size)] ? 1 : 0)))
  return { graph: graphRecord(edges, { nodeFeatures: features }), size }
})
const communities = { x: stackGraphs(communityGraphs.map((c) => c.graph)), y: communityGraphs.map((_, i) => i % 2) }

describe('on the generated sets', () => {
  it('tells the house from K(2, 3) among equal degrees, on graphs it has not seen', () => {
    const make = (seed: number) => {
      const { data } = generate(motifGraphs, { key: key(seed), knobs: { graphs: 80 } })
      return { x: stackGraphs(data.graphs), y: data.graphLabels as Tensor }
    }
    const fitted = graphClassifier().fit(make(1))
    expect(fitted.score(make(2))).toBeGreaterThan(0.95)
  })
})

describe('the learnt poolings', () => {
  it('attention puts its weight on the node that decides the class, where a mean spreads it evenly', () => {
    const onMarked = (kind: 'mean' | 'attention'): number => {
      const fitted = graphClassifier({ pooling: { kind }, layers: 1, hidden: 8, batchSize: 16 })
        .withObservables({ predict: 'all' })
        .fit(marked)
      expect(fitted.score(marked)).toBeGreaterThan(0.95)
      const weights = toArray(fitted.query(marked.x).observed['query/weights']) as number[][]
      return weights.reduce((a, row, i) => a + (row[needles[i]?.at as number] as number), 0) / weights.length
    }
    expect(onMarked('mean')).toBeCloseTo(0.1, 12)
    expect(onMarked('attention')).toBeGreaterThan(0.4)
  })

  it('top-k keeps the share of the nodes it is told to and drops the rest', () => {
    const fitted = graphClassifier({ pooling: { kind: 'topk', ratio: 0.3 }, hidden: 6, epochs: 3 })
      .withObservables({ predict: 'all' })
      .fit(mixed)
    const weights = toArray(fitted.query(mixed.x).observed['query/weights']) as number[][]
    for (const [i, g] of families.entries()) {
      const kept = (weights[i] as number[]).filter((w) => w > 0)
      expect(kept.length).toBe(Math.ceil(0.3 * g.nNodes))
      for (const w of kept) expect(w).toBeCloseTo(1 / kept.length, 12)
    }
  })

  it('DiffPool groups the nodes of planted communities together', () => {
    const fitted = graphClassifier({
      pooling: { kind: 'diffpool', clusters: 3, linkWeight: 30 },
      hidden: 8,
      epochs: 60,
      batchSize: 8,
    })
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(communities)
    const assignment = toArray(fitted.query(communities.x).observed['query/assignment']) as number[][][]
    // The share of pairs of nodes that the clusters and the planted communities put the same way (the Rand index).
    let same = 0
    let pairs = 0
    for (const [i, rows] of assignment.entries()) {
      const size = communityGraphs[i]?.size as number
      const cluster = rows.map((r) => r.indexOf(Math.max(...r)))
      for (let a = 0; a < 12; a++)
        for (let b = a + 1; b < 12; b++, pairs++)
          if ((cluster[a] === cluster[b]) === (Math.floor(a / size) === Math.floor(b / size))) same++
    }
    // One cluster for everything would score 0.36.
    expect(same / pairs).toBeGreaterThan(0.9)
    const penalty = toFlat(fitted.observed['graph/penalty'].values)
    expect(penalty.at(-1)).toBeLessThan(penalty[0] as number)
  })
})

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
    expect(graphPoolings.names).toEqual(['sum', 'mean', 'max', 'attention', 'topk', 'diffpool'])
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
