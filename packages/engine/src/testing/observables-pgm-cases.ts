/**
 * The table of the observability test of pgm: one row per indexed algorithm and estimator, one for each exported
 * algorithm without a tag (belief propagation, elimination, the junction tree, the graph-cut moves, PC, ratings, the
 * choice models), and one for each function that runs one of them in a single call. The models are small Ising and Potts
 * grids, a three-node chain, two-state HMMs and a two-label CRF; the failures are the same problems with a number that
 * is not one. Not part of the public API: `lib/pgm/observables.test.ts` reads it, with the exemptions beside it.
 */

import { parallel } from '../lib/data/index.ts'
import { adam } from '../lib/optim/index.ts'
import * as pgm from '../lib/pgm/index.ts'
import { key, normal } from '../lib/random/index.ts'
import { add, arange, mul, toFlat } from '../lib/tensor/index.ts'
import {
  bayesianCase,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  simulationCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

const { learning, causal } = pgm

const ising = (coupling = 0.4) => pgm.isingModel({ rows: 3, cols: 3, coupling, field: 0.2 })
const lost = () => ising(Number.NaN)
const potts = (coupling = 1) => pgm.pottsModel({ rows: 2, cols: 2, q: 3, coupling })
const net = () =>
  pgm.bayesNet([
    { name: 'a', states: ['0', '1'], parents: [], cpt: [0.5, 0.5] },
    { name: 'b', states: ['0', '1'], parents: ['a'], cpt: [0.9, 0.1, 0.2, 0.8] },
    { name: 'c', states: ['0', '1'], parents: ['b'], cpt: [0.7, 0.3, 0.4, 0.6] },
  ])
const square = () =>
  pgm.undirectedGraph([
    ['a', 'b'],
    ['b', 'c'],
    ['c', 'd'],
    ['d', 'a'],
  ])
const corners = ['a', 'b', 'c', 'd']

const precision = [
  [2, -1, 0],
  [-1, 2, -1],
  [0, -1, 2],
]
const field = (h: number[] = [1, 2, 3]) => pgm.gmrf(['a', 'b', 'c'], h, precision)
const prior = (mean: number[] = [0, 0]) => ({
  mean,
  covariance: [
    [1, 0],
    [0, 1],
  ],
})
const sites = [
  { kind: 'probit', weights: [1, 0.5], label: 1 },
  { kind: 'probit', weights: [-0.3, 1], label: -1 },
] as const

const index = Array.from(toFlat(arange(40)))
const counted = index.map((i) => ({ a: i % 2, b: i % 2, c: Math.floor(i / 2) % 2 }))
const gappy = [
  { a: 'x', b: 'u' },
  { a: 'x', b: null },
  { a: 'y', b: 'v' },
  { a: 'y', b: 'u' },
]
const x = normal(key(1), [80])
const y = add(mul(2, x), mul(0.5, normal(key(2), [80])))
const second = Array.from(toFlat(y))
const measured = Array.from(toFlat(x), (v, i) => ({ x: v, y: second[i] ?? 0 }))
const overflowing = measured.map((row, i) => (i === 5 ? { ...row, y: 1e200 } : row))

const hmm = {
  kind: 'categorical' as const,
  start: [0.5, 0.5],
  transition: [
    [0.6, 0.4],
    [0.4, 0.6],
  ],
  emission: [
    [0.7, 0.3],
    [0.2, 0.8],
  ],
}
const symbols = [[0, 0, 1, 1, 0, 0, 1, 1]]
const potentials = {
  logInitial: [-0.7, -0.7],
  logTransition: [
    [-0.2, -1.7],
    [-1.7, -0.2],
  ],
  logEmission: [
    [-0.3, -1.3],
    [-1.3, -0.3],
    [-0.3, -1.3],
  ],
}
const onePass = { 'R3.stop': 'one pass over the chain each way: there is no stopping test' }
const continuousHmm = {
  kind: 'gaussian' as const,
  start: [0.5, 0.5],
  transition: [
    [0.6, 0.4],
    [0.4, 0.6],
  ],
  means: [[0], [3]],
  covariances: [[[1]], [[1]]],
}
const readings = [[0, 0.2, 3, 3.1, 0.1, 2.8]]
const garbled = [[0, 0.2, Number.NaN, 3.1, 0.1, 2.8]]
const mixture = {
  start: [0.5, 0.5],
  transition: [
    [0.5, 0.5],
    [0.5, 0.5],
  ],
  weights: [[1], [1]],
  means: [[[0]], [[3]]],
  covariances: [[[[1]]], [[[1]]]],
}
const semi = {
  kind: 'categorical' as const,
  start: [0.5, 0.5],
  transition: [
    [0, 1],
    [1, 0],
  ],
  emission: [
    [0.8, 0.2],
    [0.3, 0.7],
  ],
  duration: [
    [0.5, 0.5],
    [0.5, 0.5],
  ],
}
const inputOutput = {
  kind: 'categorical' as const,
  start: [0.5, 0.5],
  transition: [
    [
      [0, 0.1],
      [0, -0.1],
    ],
    [
      [0, -0.1],
      [0, 0.1],
    ],
  ],
  emission: [
    [
      [1, 0],
      [0, 0],
    ],
    [
      [0, 0],
      [1, 0],
    ],
  ],
}
const driven = [{ inputs: [[1], [1], [-1], [-1]], observations: [0, 0, 1, 1] }]
const factorial = {
  start: [[0.5, 0.5]],
  transition: [
    [
      [0.8, 0.2],
      [0.2, 0.8],
    ],
  ],
  loadings: [[[0], [2]]],
  bias: [0],
  variances: [1],
}

const words = [
  {
    x: [{ 'w=a': 1 }, { 'w=b': 1 }],
    y: ['X', 'Y'],
  },
  {
    x: [{ 'w=b': 1 }, { 'w=a': 1 }],
    y: ['Y', 'X'],
  },
]
const unreadable = [{ x: [{ 'w=a': Number.NaN }, { 'w=b': 1 }], y: ['X', 'Y'] }]
const chain = () => pgm.linearChainCrf(['X', 'Y'], ['w=a', 'w=b'])
const tagging = (data = words) => ({ crf: chain(), data, penalty: { c2: 0.1 } })
const structured = (data = words) => ({ oracle: pgm.chainOracle(chain()), data, penalty: { c2: 0.1 } })
const general = () => pgm.generalCrf([{ name: 'y', states: ['0', '1'] }], ['f'])
const clique = { cliques: [{ variables: ['y'], features: [[], [[0, 1]] as [number, number][]] }] }
const judged = [
  { instance: clique, y: { y: '1' } },
  { instance: clique, y: { y: '0' } },
]
const tagger = () => new pgm.SequenceTagger({ vocabSize: 4, numTags: 2, embeddingDim: 4, hiddenSize: 4, key: key(0) })
const tagged = [{ tokens: [1, 2, 1], tags: [0, 1, 0] }]
const training = (learningRate = 0.1) => ({ optimizer: adam({ learningRate }), epochs: 2 })

const answers = {
  model: '2pl',
  responses: [
    [1, 0, 1],
    [1, 1, 1],
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 1],
    [1, 1, 0],
  ],
} as const
const comparisons = () =>
  pgm.pairedComparisons(3, [
    [0, 1],
    [1, 2],
    [0, 2],
    [2, 0],
    [1, 0],
  ])
const games = [
  { a: 0, b: 1, score: 1 },
  { a: 1, b: 2, score: 0.5 },
  { a: 2, b: 0, score: 0 },
]
const unscored = [{ a: 0, b: 1, score: Number.NaN }]

const sequences = [
  ['a', 'b'],
  ['b', 'c'],
] as [string, string][]
const partly = () => learning.pdag([], [['a', 'b']], [['b', 'c']])

const ordering = 'it orders the variables once: it has no objective and no distance to its end'
const exact = 'an exact finite procedure: it has no objective and no distance to its end'
const search = 'a finite search over graphs or edges: it has no measure of the distance to its end'
const fixedPoint = 'a fixed-point iteration of messages: it descends no objective'
const bounded = 'it reports a dual bound and the best assignment so far, and neither is a quantity (README 2.8)'

export const notCovered: Readonly<Record<string, string>> = {
  generalCrfOracle: 'a structured oracle: it fits nothing and writes no tape',
  graphOracle: 'a structured oracle: it fits nothing and writes no tape',
  hiddenStateOracle: 'a structured oracle: it fits nothing and writes no tape',
  partialLabelOracle: 'a structured oracle: it fits nothing and writes no tape',
  semiMarkovOracle: 'a structured oracle: it fits nothing and writes no tape',
}

export const cases: readonly ObservableCase[] = [
  solverCase('eliminationOrderAlgorithm', () => pgm.eliminationOrderAlgorithm(square(), corners), {
    skip: { 'R3.objective': ordering, 'R3.stop': ordering },
  }),
  solverCase('maximumCardinalitySearchAlgorithm', () => pgm.maximumCardinalitySearchAlgorithm(square()), {
    skip: { 'R3.objective': ordering, 'R3.stop': ordering },
  }),
  solverCase('variableEliminationAlgorithm', () => pgm.variableEliminationAlgorithm(net(), ['a']), {
    skip: { 'R3.objective': exact, 'R3.stop': exact },
  }),
  solverCase('junctionTreeAlgorithm', () => pgm.junctionTreeAlgorithm(net()), {
    skip: { 'R3.objective': exact, 'R3.stop': exact },
  }),

  solverCase('beliefPropagationAlgorithm', () => pgm.beliefPropagationAlgorithm(ising()), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => pgm.beliefPropagationAlgorithm(lost())),
  }),
  solverCase('expectationPropagationAlgorithm', () => pgm.expectationPropagationAlgorithm(ising()), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => pgm.expectationPropagationAlgorithm(lost())),
  }),
  solverCase('gaussianBpAlgorithm', () => pgm.gaussianBpAlgorithm(field()), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => pgm.gaussianBpAlgorithm(field([Number.NaN, 2, 3]))),
  }),
  solverCase('gaussianEpAlgorithm', () => pgm.gaussianEpAlgorithm(prior(), sites), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => pgm.gaussianEpAlgorithm(prior([Number.NaN, 0]), sites)),
  }),
  solverCase('meanFieldAlgorithm', () => pgm.meanFieldAlgorithm(ising()), {
    failure: failureFixture(() => pgm.meanFieldAlgorithm(lost())),
  }),
  solverCase('variationalMessagePassingAlgorithm', () => pgm.variationalMessagePassingAlgorithm(ising()), {
    failure: failureFixture(() => pgm.variationalMessagePassingAlgorithm(lost())),
  }),
  solverCase('treeReweightedAlgorithm', () => pgm.treeReweightedAlgorithm(ising()), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => pgm.treeReweightedAlgorithm(lost())),
  }),
  solverCase('mplpAlgorithm', () => pgm.mplpAlgorithm(ising()), {
    skip: { 'R3.objective': bounded },
    failure: failureFixture(() => pgm.mplpAlgorithm(lost())),
  }),
  // AD3 and the graph-cut moves reject a factor value that is not a number when they are built, so they have no fixture.
  solverCase('ad3Algorithm', () => pgm.ad3Algorithm(ising()), {
    skip: { 'R3.objective': bounded },
  }),
  solverCase('iteratedConditionalModes', () => pgm.iteratedConditionalModes(ising()), {
    failure: failureFixture(() => pgm.iteratedConditionalModes(lost())),
  }),
  solverCase('alphaExpansionAlgorithm', () => pgm.alphaExpansionAlgorithm(potts())),
  solverCase('alphaBetaSwapAlgorithm', () => pgm.alphaBetaSwapAlgorithm(potts())),

  simulationCase('gibbsSamplingAlgorithm', () => pgm.gibbsSamplingAlgorithm(ising()), {
    randomSteps: true,
    failure: failureFixture(() => pgm.gibbsSamplingAlgorithm(lost())),
  }),
  simulationCase('pottsSamplerAlgorithm', () => pgm.pottsSamplerAlgorithm('swendsen-wang', { L: 6, beta: 0.4 }), {
    randomSteps: true,
  }),
  simulationCase('rejectionSampleAlgorithm', () => pgm.rejectionSampleAlgorithm(net(), 20, { b: '1' })),
  simulationCase('likelihoodWeightingAlgorithm', () => pgm.likelihoodWeightingAlgorithm(net(), 20, { b: '1' })),

  solverCase('irtAlgorithm', () => pgm.irtAlgorithm(answers)),
  solverCase('choiceAlgorithm', () => pgm.choiceAlgorithm(comparisons())),
  onlineCase('ratingAlgorithm', () => pgm.ratingAlgorithm('elo', games, 3).algorithm, {
    failure: failureFixture(() => pgm.ratingAlgorithm('elo', unscored, 2).algorithm),
  }),

  solverCase('emAlgorithm', () => learning.emAlgorithm(pgm.dag([['a', 'b']]), gappy, { key: key(0) })),
  solverCase('baumWelchAlgorithm', () => learning.baumWelchAlgorithm(symbols, hmm), {}),
  solverCase('baumWelchAlgorithm:gaussian', () => learning.baumWelchAlgorithm(readings, continuousHmm), {
    failure: failureFixture(() => learning.baumWelchAlgorithm(garbled, continuousHmm)),
  }),
  bayesianCase('forwardBackwardAlgorithm', () => pgm.forwardBackwardAlgorithm(potentials), { skip: onePass }),
  bayesianCase('chainViterbiAlgorithm', () => pgm.chainViterbiAlgorithm(potentials), { skip: onePass }),
  solverCase('viterbiTrainingAlgorithm', () => learning.viterbiTrainingAlgorithm(readings, continuousHmm), {
    failure: failureFixture(() => learning.viterbiTrainingAlgorithm(garbled, continuousHmm)),
  }),
  solverCase('gmmHmmAlgorithm', () => learning.gmmHmmAlgorithm(readings, mixture), {
    failure: failureFixture(() => learning.gmmHmmAlgorithm(garbled, mixture)),
  }),
  solverCase('hsmmAlgorithm', () => learning.hsmmAlgorithm(symbols, semi)),
  solverCase('ioHmmAlgorithm', () => learning.ioHmmAlgorithm(driven, inputOutput)),
  solverCase('factorialHmmAlgorithm', () => learning.factorialHmmAlgorithm(readings, factorial), {
    failure: failureFixture(() => learning.factorialHmmAlgorithm(garbled, factorial)),
  }),
  solverCase('chowLiuAlgorithm', () => learning.chowLiuAlgorithm(counted), {
    skip: { 'R3.objective': search, 'R3.stop': search },
  }),
  solverCase('hillClimbAlgorithm', () => learning.hillClimbAlgorithm(counted), { skip: { 'R3.stop': search } }),
  solverCase(
    'hillClimbAlgorithm:truth',
    () => learning.hillClimbAlgorithm(counted, { truth: pgm.dag([['a', 'b']], ['a', 'b', 'c']) }),
    { skip: { 'R3.stop': search } },
  ),
  solverCase('pcAlgorithm', () => learning.pcAlgorithm(counted), {
    skip: { 'R3.objective': search, 'R3.stop': search },
  }),
  solverCase('meekRulesAlgorithm', () => learning.meekRulesAlgorithm(partly()), {
    skip: { 'R3.objective': exact, 'R3.stop': exact },
  }),
  solverCase('cpdagAlgorithm', () => learning.cpdagAlgorithm(pgm.dag(sequences)), {
    skip: { 'R3.objective': exact, 'R3.stop': exact },
  }),
  solverCase('pdagToDagAlgorithm', () => learning.pdagToDagAlgorithm(partly()), {
    skip: { 'R3.objective': exact, 'R3.stop': exact },
  }),

  // GES and DirectLiNGAM reject a row without a number when they are built, so they have no fixture.
  solverCase('gesAlgorithm', () => causal.gesAlgorithm(measured), { skip: { 'R3.stop': search } }),
  solverCase('directLingamAlgorithm', () => causal.directLingamAlgorithm(measured), {
    skip: { 'R3.objective': ordering, 'R3.stop': ordering },
  }),
  solverCase('notearsAlgorithm', () => causal.notearsAlgorithm(measured, { innerSteps: 20 }), {
    skip: {
      'R3.objective': 'it records the least-squares loss, only the smooth part of what it minimises (README 2.8)',
      'R3.stop': 'it stops on the acyclicity constraint h, a constraint violation, which is not a quantity',
    },
    failure: failureFixture(() => causal.notearsAlgorithm(overflowing, { innerSteps: 5 })),
  }),
  solverCase('fciAlgorithm', () => causal.fciAlgorithm(counted), {
    skip: { 'R3.objective': search, 'R3.stop': search },
  }),

  solverCase('crfTrainAlgorithm', () => pgm.crfTrainAlgorithm(tagging()), {
    failure: failureFixture(() => pgm.crfTrainAlgorithm(tagging(unreadable))),
  }),
  solverCase('crfTrainingAlgorithm', () => pgm.crfTrainingAlgorithm(chain(), words, { c2: 0.1 }), {
    failure: failureFixture(() => pgm.crfTrainingAlgorithm(chain(), unreadable, { c2: 0.1 })),
  }),
  solverCase('structuredTrainAlgorithm', () => pgm.structuredTrainAlgorithm(structured()), {
    failure: failureFixture(() => pgm.structuredTrainAlgorithm(structured(unreadable))),
  }),
  solverCase(
    'structuredTrainAlgorithm:perceptron',
    () => pgm.structuredTrainAlgorithm(structured(), { solver: { kind: 'perceptron' } }),
    {
      randomSteps: true,
      skip: { 'R3.stop': 'the perceptron stops at a pass with no error: it has no distance to its end' },
    },
  ),
  solverCase('structuredSvmAlgorithm', () => pgm.structuredSvmAlgorithm(structured()), {
    randomSteps: true,
    failure: failureFixture(() => pgm.structuredSvmAlgorithm(structured(unreadable))),
  }),
  solverCase(
    'structuredSvmAlgorithm:subgradient',
    () => pgm.structuredSvmAlgorithm(structured(), { solver: { kind: 'subgradient' } }),
    { startOnly: true },
  ),
  solverCase(
    'structuredSvmAlgorithm:bcfw',
    () => pgm.structuredSvmAlgorithm(structured(), { solver: { kind: 'bcfw' } }),
    { randomSteps: true },
  ),
  solverCase('structuredSvmAlgorithm:n-slack', () =>
    pgm.structuredSvmAlgorithm(structured(), { solver: { kind: 'n-slack' } }),
  ),
  trainerCase('taggerAlgorithm', () => pgm.taggerAlgorithm(tagger(), tagged, training()), {
    failure: failureFixture(() => pgm.taggerAlgorithm(tagger(), tagged, training(1e300))),
  }),

  estimatorCase(
    'crf',
    () => pgm.crf({ c2: 0.1 }),
    pgm.crfData(
      words.map((w) => w.x),
      words.map((w) => w.y),
    ),
  ),
  estimatorCase(
    'graphCrfEstimator',
    () => pgm.graphCrfEstimator({ structure: pgm.treeCrf, c2: 0.1 }),
    pgm.graphCrfData(
      [
        pgm.treeInput([{ f: 1 }, { f: 0 }], { parents: [-1, 0] }),
        pgm.treeInput([{ f: 0 }, { f: 1 }], { parents: [-1, 0] }),
      ],
      [
        ['a', 'b'],
        ['b', 'a'],
      ],
    ),
    { plain: 'a direct estimator: it has fit, no method or session' },
  ),

  estimatorCase(
    'hmmTagger',
    () => pgm.hmmTagger(),
    pgm.crfData(
      words.map((w) => w.x.map((features) => Object.keys(features).join(' '))),
      words.map((w) => w.y),
    ),
    {
      plain: 'counting in one pass: it has fit, no method or session',
      skip: {
        'R4.end':
          'a count in one call: the one-call base writes its channels to fitted.run, nothing to the tracer (O-F04)',
      },
    },
  ),

  estimatorCase(
    'wordAligner',
    () => pgm.wordAligner({ iterations: 6, warmup: 3 }),
    pgm.alignmentData(
      parallel(
        ['the cat sleeps', 'the dog sleeps', 'the dog sees the cat', 'a cat'],
        ['le chat dort', 'le chien dort', 'le chien voit le chat', 'un chat'],
      ),
    ),
    { steps: 9 },
  ),

  pathCase('eliminationOrder', (tracer, policy) =>
    pgm.eliminationOrder(square(), corners, 'minFill', {}, { tracer, policy }),
  ),
  pathCase('maximumCardinalitySearch', (tracer, policy) => pgm.maximumCardinalitySearch(square(), { tracer, policy })),
  pathCase('variableElimination', (tracer, policy) => pgm.variableElimination(net(), ['a'], { tracer, policy })),
  pathCase('calibrate', (tracer, policy) => pgm.calibrate(net(), { tracer, policy })),
  pathCase('beliefPropagation', (tracer, policy) => pgm.beliefPropagation(ising(), { tracer, policy })),
  pathCase('expectationPropagation', (tracer, policy) => pgm.expectationPropagation(ising(), { tracer, policy })),
  pathCase('gaussianBeliefPropagation', (tracer, policy) => pgm.gaussianBeliefPropagation(field(), { tracer, policy })),
  pathCase('gaussianEp', (tracer, policy) => pgm.gaussianEp(prior(), sites, { tracer, policy })),
  pathCase('meanField', (tracer, policy) => pgm.meanField(ising(), { tracer, policy })),
  pathCase('variationalMessagePassing', (tracer, policy) => pgm.variationalMessagePassing(ising(), { tracer, policy })),
  pathCase('treeReweighted', (tracer, policy) => pgm.treeReweighted(ising(), { tracer, policy })),
  pathCase('mplp', (tracer, policy) => pgm.mplp(ising(), { tracer, policy })),
  pathCase('ad3Map', (tracer, policy) => pgm.ad3Map(ising(), { tracer, policy })),
  pathCase('localSearchMap', (tracer, policy) => pgm.localSearchMap(ising(), { tracer, policy })),
  pathCase('alphaExpansion', (tracer, policy) => pgm.alphaExpansion(potts(), { tracer, policy })),
  pathCase('alphaBetaSwap', (tracer, policy) => pgm.alphaBetaSwap(potts(), { tracer, policy })),
  pathCase('gibbsSample', (tracer, policy) => pgm.gibbsSample(ising(), key(0), 5, { burnIn: 2, tracer, policy })),
  pathCase('rejectionSample', (tracer, policy) =>
    pgm.rejectionSample(net(), key(0), 20, { b: '1' }, { tracer, policy }),
  ),
  pathCase('likelihoodWeighting', (tracer, policy) =>
    pgm.likelihoodWeighting(net(), key(0), 20, { b: '1' }, { tracer, policy }),
  ),
  pathCase('fitIrt', (tracer, policy) => pgm.fitIrt(answers, { maxSteps: 5, tracer, policy })),
  pathCase('fitPlackettLuce', (tracer, policy) => pgm.fitPlackettLuce(comparisons(), { tracer, policy })),
  pathCase('expectationMaximisation', (tracer, policy) =>
    learning.expectationMaximisation(pgm.dag([['a', 'b']]), gappy, { key: key(0), tracer, policy }),
  ),
  pathCase('baumWelch', (tracer, policy) =>
    learning.baumWelch(symbols, { states: 2, emission: 'categorical', key: key(0), maxIter: 5, tracer, policy }),
  ),
  pathCase('chowLiu', (tracer, policy) => learning.chowLiu(counted, { tracer, policy })),
  pathCase('hillClimb', (tracer, policy) => learning.hillClimb(counted, { tracer, policy })),
  pathCase('pc', (tracer, policy) => learning.pc(counted, { tracer, policy })),
  pathCase('meekRules', (tracer, policy) => learning.meekRules(partly(), { tracer, policy })),
  pathCase('pdagToDag', (tracer, policy) => learning.pdagToDag(partly(), { tracer, policy })),
  pathCase('ges', (tracer, policy) => causal.ges(measured, { tracer, policy })),
  pathCase('directLingam', (tracer, policy) => causal.directLingam(measured, { tracer, policy })),
  pathCase('notears', (tracer, policy) => causal.notears(measured, { innerSteps: 20, maxIter: 3, tracer, policy })),
  pathCase('fci', (tracer, policy) => causal.fci(counted, { tracer, policy })),
  pathCase('trainCrf', (tracer, policy) => pgm.trainCrf(chain(), words, { tracer, policy }, 5)),
  pathCase('fitCrf', (tracer, policy) => pgm.fitCrf(words, { c2: 0.1, maxIter: 5, tracer, policy })),
  pathCase('fitGeneralCrf', (tracer, policy) => pgm.fitGeneralCrf(general(), judged, { maxIter: 5, tracer, policy })),
  pathCase('trainStructured', (tracer, policy) => pgm.trainStructured(structured(), { tracer, policy }, 5)),
  pathCase('trainStructuredSvm', (tracer, policy) => pgm.trainStructuredSvm(structured(), { tracer, policy }, 5)),
  pathCase('fitTagger', (tracer, policy) => pgm.fitTagger(tagger(), tagged, { ...training(), tracer, policy })),
]
