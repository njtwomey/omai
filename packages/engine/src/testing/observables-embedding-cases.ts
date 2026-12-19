/**
 * The table of the observability test of embedding: one row per indexed algorithm and estimator and the one-call
 * trainings that take a tracer. The data are a few sentences over a handful of words, a tree of seven nodes and a graph
 * of six; the failures are learning rates that lose the parameters. Not part of the public API:
 * `lib/embedding/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as E from '../lib/embedding/index.ts'
import { adjacencyMatrix, graph } from '../lib/graph/index.ts'
import { key } from '../lib/random/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

const sentences = [
  ['a', 'b', 'c', 'd'],
  ['b', 'c', 'e', 'a'],
  ['d', 'e', 'a', 'c'],
  ['c', 'a', 'b', 'e'],
]
const glove = () => E.gloveProblem(sentences, { dimension: 4 }, key(0))
const words = () => E.word2vecProblem(sentences, { dimension: 4 }, key(0))
const triples = { heads: [0, 1, 2, 3], relations: [0, 0, 1, 1], tails: [1, 2, 3, 0] }
const isA = [
  [1, 0],
  [2, 0],
  [3, 1],
  [4, 1],
  [5, 2],
  [6, 2],
] as const
const ring = graph([
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 0],
])

// The ring as its adjacency matrix.
const adjacency = adjacencyMatrix(ring)
const fitted = {
  skip: { 'R3.stop': 'a fixed number of epochs: nothing is tested' },
}

/** The cases of embedding. */
export const cases: readonly ObservableCase[] = [
  solverCase('gloveAdaGradAlgorithm', () => E.gloveAdaGradAlgorithm(glove(), { epochs: 2, batch: 8 }), {
    randomSteps: true,
    steps: 20,
    failure: failureFixture(() => E.gloveAdaGradAlgorithm(glove(), { epochs: 5, learningRate: 1e300 })),
  }),
  solverCase('word2vecSgdAlgorithm', () => E.word2vecSgdAlgorithm(words(), { epochs: 1, batch: 8 }), {
    steps: 20,
    failure: failureFixture(() => E.word2vecSgdAlgorithm(words(), { epochs: 3, learningRate: 1e308 })),
  }),
  pathCase('trainGlove', (tracer, policy) =>
    E.trainGlove(sentences, { dimension: 4, maxSteps: 10 }, key(0), { tracer, policy }),
  ),
  pathCase('trainWord2vec', (tracer, policy) =>
    E.trainWord2vec(sentences, { dimension: 4, maxSteps: 10 }, key(0), { tracer, policy }),
  ),
  pathCase('trainKg', (tracer, policy) =>
    E.trainKg(triples, 4, 2, { dimension: 4, maxSteps: 10 }, key(0), { tracer, policy }),
  ),
  estimatorCase(
    'node2vec',
    () => E.node2vec({ dimension: 4, walksPerNode: 2, length: 5 }),
    { x: adjacency },
    { ...fitted, startOnly: true },
  ),
  estimatorCase(
    'hyperbolicEmbedding',
    () => E.hyperbolicEmbedding({ dimension: 2, epochs: 3, rate: 0.1 }),
    { x: isA },
    { ...fitted, startOnly: true },
  ),
  solverCase('poincareAlgorithm', () => E.poincareAlgorithm(isA, 7, { dimension: 2, epochs: 3, rate: 0.1 }, key(0)), {
    steps: 3,
    skip: { 'R3.stop': 'a fixed number of epochs: nothing is tested' },
  }),
  pathCase('node2vecEmbedding', (tracer, policy) =>
    E.node2vecEmbedding(ring, { dimension: 4, walksPerNode: 2, length: 5, tracer, policy }, key(0)),
  ),
  pathCase('poincareEmbedding', (tracer, policy) =>
    E.poincareEmbedding(isA, 7, { dimension: 2, epochs: 3, rate: 0.1, tracer, policy }, key(0)),
  ),
]

/** Indexed methods of embedding with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
