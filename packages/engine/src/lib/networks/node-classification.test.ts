import { describe, expect, it } from 'vitest'
import { pairwiseDistances } from '../distances/index.ts'
import { adjacencyMatrix, karateClubGraph, normalisedAdjacency } from '../graph/index.ts'
import { harmonicLabels } from '../learn/semi-supervised.ts'
import { key, normal, permutation } from '../random/index.ts'
import {
  add,
  concat,
  item,
  matmul,
  relu,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import { stateFromJson } from '../trace/index.ts'
import { gcnClassifier } from './node-classification.ts'

const club = karateClubGraph()
const x = adjacencyMatrix(club, { weighted: false })
/** The club each member joined: 0 Mr. Hi, 1 Officer. */
const truth = club.nodeData.map((d) => (d?.['club'] === 'Officer' ? 1 : 0))
/** Only the two leaders known. */
const leaders = truth.map((c, i) => (i === 0 || i === 33 ? c : -1))

/** The share of unlabelled nodes put in the right club. */
function accuracy(found: readonly number[], y: readonly number[]): number {
  const unknown = y.map((v, i) => (v < 0 ? i : -1)).filter((i) => i >= 0)
  return unknown.filter((i) => found[i] === truth[i]).length / unknown.length
}

/** One member of each club, drawn by a seed. */
function oneEach(seed: number): number[] {
  const order = Array.from(toFlat(permutation(key(seed), 34)))
  const chosen = [0, 1].map((c) => order.find((i) => truth[i] === c))
  return truth.map((c, i) => (chosen.includes(i) ? c : -1))
}

const last = (values: unknown): Tensor => (values as readonly Tensor[]).at(-1) as Tensor

describe('gcnClassifier', () => {
  it('computes the matrix form of two convolutions, with the normalised adjacency', () => {
    const fitted = gcnClassifier({ steps: 5 })
      .withObservables({ fit: { 'gnn/distance': true }, predict: 'all' })
      .fit({ x, y: leaders }, { key: key(0) })
    type Layer = { lin: { weight: TensorLike }; bias: TensorLike }
    const [first, second] = Object.values(stateFromJson(fitted.params.weights) as Record<string, Layer>) as [
      Layer,
      Layer,
    ]
    const s = normalisedAdjacency(x)
    const through = (h: TensorLike, layer: Layer) =>
      add(matmul(matmul(s, h), swapaxes(layer.lin.weight, 0, 1)), layer.bias)
    const hidden = relu(add(matmul(s, swapaxes(first.lin.weight, 0, 1)), first.bias))
    const logits = toFlat(through(hidden, second))
    const found = toFlat(fitted.query(x).observed['query/logits'])
    for (const [i, v] of logits.entries()) expect(found[i]).toBeCloseTo(v, 10)
    // With no unit dead, the recorded spread of the last layer is the mean cosine distance between different nodes.
    const spread = item(sum(pairwiseDistances(through(hidden, second), undefined, 'cosine')) as Tensor) / (34 * 33)
    expect(toFlat(last(fitted.observed['gnn/distance'].values))[1]).toBeCloseTo(spread, 10)
  })

  it('splits the karate club as label propagation does, and better from one member of each club', () => {
    const exact = gcnClassifier().fit({ x, y: leaders }, { key: key(0) })
    expect(accuracy(exact.transduction, leaders)).toBeGreaterThan(0.9)
    expect(accuracy(harmonicLabels(x, leaders).labels, leaders)).toBeGreaterThan(0.9)
    const trials = Array.from({ length: 10 }, (_, seed) => {
      const y = oneEach(seed)
      const fitted = gcnClassifier().fit({ x, y }, { key: key(seed) })
      return [accuracy(fitted.transduction, y), accuracy(harmonicLabels(x, y).labels, y)] as const
    })
    const mean = (at: 0 | 1): number => trials.reduce((a, t) => a + t[at], 0) / trials.length
    expect(mean(0)).toBeGreaterThan(0.8)
    expect(mean(0)).toBeGreaterThan(mean(1) + 0.05)
  })

  it('smooths the nodes into one another when it is too deep', () => {
    const run = (layers: number) =>
      gcnClassifier({ layers, activation: 'tanh' })
        .withObservables({ fit: { 'gnn/distance': true } })
        .fit({ x, y: leaders }, { key: key(0) })
    const shallow = run(2)
    const deep = run(16)
    const distances = (model: typeof deep): number[] => Array.from(toFlat(last(model.observed['gnn/distance'].values)))
    expect(Math.min(...distances(shallow))).toBeGreaterThan(0.5)
    expect(Math.min(...distances(deep))).toBeLessThan(0.05)
    expect(accuracy(deep.transduction, leaders)).toBeLessThan(0.7)
  })

  it('records a loss that falls, comes back from its parameters and changes nothing by recording', () => {
    const settings = { steps: 40 }
    const plain = gcnClassifier(settings).fit({ x, y: leaders }, { key: key(2) })
    const seen = gcnClassifier(settings)
      .withObservables({ fit: 'all' })
      .fit({ x, y: leaders }, { key: key(2) })
    expect(seen.params).toEqual(plain.params)
    const losses = Array.from(toFlat(seen.observed['gnn/loss'].values))
    expect(losses.length).toBe(40)
    expect(losses.at(-1) as number).toBeLessThan(0.1 * (losses[0] as number))
    expect(last(seen.observed['gnn/probabilities'].values).shape).toEqual([34, 2])
    expect(last(seen.observed['gnn/embedding'].values).shape).toEqual([34, 8])
    const again = gcnClassifier(settings).revive(plain.params)
    expect(Array.from(toFlat(again.predict(x)))).toEqual(Array.from(toFlat(plain.predict(x))))
    expect(plain.predictProba(x).shape).toEqual([34, 2])
    expect(plain.score({ x, y: truth })).toBeGreaterThan(0.9)
  })

  it('reads node features after the adjacency matrix, and learns from them what the edges do not say', () => {
    // Forty nodes and no edges at all, so nothing but its own features speaks for a node; the class is the sign of
    // the first one.
    const n = 40
    const graph = zeros([n, n])
    const features = normal(key(8), [n, 2])
    const cls = Array.from(toFlat(features))
      .filter((_, i) => i % 2 === 0)
      .map((v) => (v > 0 ? 1 : 0))
    const y = cls.map((c, i) => (i < 20 ? c : -1))
    const withThem = concat([graph, features], 1) as Tensor
    const settings = { steps: 60 }
    const share = (found: readonly number[]) => cls.filter((c, i) => i >= 20 && found[i] === c).length / 20
    const read = gcnClassifier(settings).fit({ x: withThem, y }, { key: key(1) })
    const blind = gcnClassifier(settings).fit({ x: graph, y }, { key: key(1) })
    expect(share(read.transduction)).toBeGreaterThan(0.85)
    expect(share(blind.transduction)).toBeLessThan(0.75)
    expect(read.nFeaturesIn).toBe(n + 2)
    expect(Array.from(toFlat(gcnClassifier().revive(read.params).predict(withThem)))).toEqual(
      Array.from(toFlat(read.predict(withThem))),
    )
    expect(() => read.predict(graph)).toThrow(/feature columns/)
  })

  it('seeks back to any step and goes on as the straight run does', () => {
    const model = gcnClassifier({ steps: 10 })
    const session = model.session({ x, y: leaders }, { key: key(3) })
    session.advance({ steps: 8 })
    const early = Array.from(toFlat(session.fittedAt(4).predictProba?.(x) as Tensor))
    const straight = model.session({ x, y: leaders }, { key: key(3) })
    straight.advance({ steps: 4 })
    expect(early).toEqual(Array.from(toFlat(straight.fittedAt(4).predictProba?.(x) as Tensor)))
  })

  it('refuses a graph that is not square, targets of another length and labels of one class', () => {
    expect(() => gcnClassifier().fit({ x: [[0, 1]], y: [0] })).toThrow(/adjacency|class/)
    expect(() => gcnClassifier().fit({ x, y: [0, 1] })).toThrow(/one target a node/)
    expect(() => gcnClassifier().fit({ x, y: truth.map((_, i) => (i === 0 ? 0 : -1)) })).toThrow(/two classes/)
    const fitted = gcnClassifier({ steps: 1 }).fit({ x, y: leaders })
    expect(() =>
      fitted.predict([
        [0, 1],
        [1, 0],
      ]),
    ).toThrow(/adjacency/)
  })
})
