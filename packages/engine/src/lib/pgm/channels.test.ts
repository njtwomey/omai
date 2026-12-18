import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { adam } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, mul, toFlat } from '../tensor/index.ts'
import { directLingamChannels, gesChannels, notearsChannels } from './causal/discovery.ts'
import { fciChannels } from './causal/fci.ts'
import { choiceChannels } from './choice-models.ts'
import * as pgm from './index.ts'
import { beliefPropagationChannels } from './inference/belief-propagation.ts'
import { pottsSamplerChannels } from './inference/cluster-updates.ts'
import { variableEliminationChannels } from './inference/elimination.ts'
import { expectationPropagationChannels, gaussianEpChannels } from './inference/ep.ts'
import { gaussianBpChannels } from './inference/gaussian-bp.ts'
import { moveMakingChannels } from './inference/graph-cut-map.ts'
import { junctionTreeChannels } from './inference/junction-tree.ts'
import { ad3Channels } from './inference/lp-relaxation-map.ts'
import { iteratedConditionalModesChannels, mplpChannels } from './inference/map.ts'
import { gibbsSamplingChannels, importanceChannels } from './inference/sampling.ts'
import {
  meanFieldChannels,
  treeReweightedChannels,
  variationalMessagePassingChannels,
} from './inference/variational.ts'
import { irtChannels } from './irt.ts'
import { baumWelchChannels } from './learning/baum-welch.ts'
import { meekChannels, pdagToDagChannels } from './learning/equivalence.ts'
import { factorialHmmChannels } from './learning/factorial-hmm.ts'
import { gmmHmmChannels } from './learning/gmm-hmm.ts'
import { viterbiTrainingChannels } from './learning/hmm-variants.ts'
import { hsmmChannels } from './learning/hsmm.ts'
import { ioHmmChannels } from './learning/io-hmm.ts'
import { emChannels } from './learning/parameters.ts'
import { chowLiuChannels, hillClimbChannels, pcChannels } from './learning/structure.ts'
import { crfTrainingChannels } from './structured/crf.ts'
import { crfTrainChannels } from './structured/crf-training.ts'
import { taggerChannels } from './structured/sequence-tagger.ts'
import { structuredTrainChannels } from './structured/solvers.ts'
import { structuredSvmChannels } from './structured/structured-svm.ts'
import { eliminationOrderChannels, maximumCardinalitySearchChannels } from './triangulation.ts'

const { learning, causal } = pgm
const ising = (coupling = 0.4) => pgm.isingModel({ rows: 3, cols: 3, coupling, field: 0.2 })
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
const chain = () => pgm.linearChainCrf(['X', 'Y'], ['w=a', 'w=b'])
const tagging = (data = words) => ({ crf: chain(), data, penalty: { c2: 0.1 } })
const structured = (data = words) => ({ oracle: pgm.chainOracle(chain()), data, penalty: { c2: 0.1 } })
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
const sequences = [
  ['a', 'b'],
  ['b', 'c'],
] as [string, string][]
const partly = () => learning.pdag([], [['a', 'b']], [['b', 'c']])

describeAlgorithmChannels([
  algorithmRow(() => pgm.choiceAlgorithm(comparisons()), choiceChannels, 30),
  algorithmRow(() => pgm.irtAlgorithm(answers), irtChannels, 30),
  algorithmRow(() => pgm.eliminationOrderAlgorithm(square(), corners), eliminationOrderChannels, 30),
  algorithmRow(() => pgm.maximumCardinalitySearchAlgorithm(square()), maximumCardinalitySearchChannels, 30),
  algorithmRow(() => causal.gesAlgorithm(measured), gesChannels, 30),
  algorithmRow(() => causal.directLingamAlgorithm(measured), directLingamChannels, 30),
  algorithmRow(() => causal.notearsAlgorithm(measured, { innerSteps: 20 }), notearsChannels, 30),
  algorithmRow(() => causal.fciAlgorithm(counted), fciChannels, 30),
  algorithmRow(() => pgm.beliefPropagationAlgorithm(ising()), beliefPropagationChannels, 30),
  algorithmRow(() => pgm.pottsSamplerAlgorithm('swendsen-wang', { L: 6, beta: 0.4 }), pottsSamplerChannels, 30),
  algorithmRow(() => pgm.variableEliminationAlgorithm(net(), ['a']), variableEliminationChannels, 30),
  algorithmRow(() => pgm.expectationPropagationAlgorithm(ising()), expectationPropagationChannels, 30),
  algorithmRow(() => pgm.gaussianEpAlgorithm(prior(), sites), gaussianEpChannels, 30),
  algorithmRow(() => pgm.gaussianBpAlgorithm(field()), gaussianBpChannels, 30),
  algorithmRow(() => pgm.alphaExpansionAlgorithm(potts()), moveMakingChannels, 30),
  algorithmRow(() => pgm.alphaBetaSwapAlgorithm(potts()), moveMakingChannels, 30),
  algorithmRow(() => pgm.junctionTreeAlgorithm(net()), junctionTreeChannels, 30),
  algorithmRow(() => pgm.ad3Algorithm(ising()), ad3Channels, 30),
  algorithmRow(() => pgm.mplpAlgorithm(ising()), mplpChannels, 30),
  algorithmRow(() => pgm.iteratedConditionalModes(ising()), iteratedConditionalModesChannels, 30),
  algorithmRow(() => pgm.rejectionSampleAlgorithm(net(), key(0), 20, { b: '1' }), importanceChannels, 30),
  algorithmRow(() => pgm.likelihoodWeightingAlgorithm(net(), key(0), 20, { b: '1' }), importanceChannels, 30),
  algorithmRow(() => pgm.gibbsSamplingAlgorithm(ising()), gibbsSamplingChannels, 30),
  algorithmRow(() => pgm.meanFieldAlgorithm(ising()), meanFieldChannels, 30),
  algorithmRow(() => pgm.variationalMessagePassingAlgorithm(ising()), variationalMessagePassingChannels, 30),
  algorithmRow(() => pgm.treeReweightedAlgorithm(ising()), treeReweightedChannels, 30),
  algorithmRow(() => pgm.forwardBackwardAlgorithm(potentials), pgm.forwardBackwardChannels, 30),
  algorithmRow(() => pgm.chainViterbiAlgorithm(potentials), pgm.chainViterbiChannels, 30),
  algorithmRow(() => learning.baumWelchAlgorithm(symbols, hmm), baumWelchChannels, 30),
  algorithmRow(() => learning.meekRulesAlgorithm(partly()), meekChannels, 30),
  algorithmRow(() => learning.cpdagAlgorithm(pgm.dag(sequences)), meekChannels, 30),
  algorithmRow(() => learning.pdagToDagAlgorithm(partly()), pdagToDagChannels, 30),
  algorithmRow(() => learning.factorialHmmAlgorithm(readings, factorial), factorialHmmChannels, 30),
  algorithmRow(() => learning.gmmHmmAlgorithm(readings, mixture), gmmHmmChannels, 30),
  algorithmRow(() => learning.viterbiTrainingAlgorithm(readings, continuousHmm), viterbiTrainingChannels, 30),
  algorithmRow(() => learning.hsmmAlgorithm(symbols, semi), hsmmChannels, 30),
  algorithmRow(() => learning.ioHmmAlgorithm(driven, inputOutput), ioHmmChannels, 30),
  algorithmRow(() => learning.emAlgorithm(pgm.dag([['a', 'b']]), gappy, { key: key(0) }), emChannels, 30),
  algorithmRow(() => learning.chowLiuAlgorithm(counted), chowLiuChannels, 30),
  algorithmRow(() => learning.pcAlgorithm(counted), pcChannels, 30),
  algorithmRow(
    () => learning.hillClimbAlgorithm(counted, { truth: pgm.dag([['a', 'b']], ['a', 'b', 'c']) }),
    hillClimbChannels,
    30,
  ),
  algorithmRow(() => pgm.crfTrainAlgorithm(tagging()), crfTrainChannels, 30),
  algorithmRow(() => pgm.crfTrainingAlgorithm(chain(), words, { c2: 0.1 }), crfTrainingChannels, 30),
  algorithmRow(() => pgm.structuredTrainAlgorithm(structured()), structuredTrainChannels, 30),
  algorithmRow(() => pgm.structuredSvmAlgorithm(structured()), structuredSvmChannels, 30, [
    () => pgm.structuredSvmAlgorithm(structured(), { solver: { kind: 'n-slack' } }),
  ]),
  algorithmRow(
    () =>
      pgm.taggerAlgorithm(
        new pgm.SequenceTagger({ vocabSize: 4, numTags: 3, embeddingDim: 4, hiddenSize: 4, key: key(0) }),
        [{ tokens: [1, 2, 1], tags: [0, 1, 2] }],
        { optimizer: adam({ learningRate: 0.1 }), epochs: 2, tagNames: ['O', 'B-x', 'I-x'] },
      ),
    taggerChannels,
    10,
  ),
])
