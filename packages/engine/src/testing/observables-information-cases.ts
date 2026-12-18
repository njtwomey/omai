/**
 * The table of the observability test of information: the iterations on channels, sources and joint distributions as
 * solvers, and the coding, parsing and merging algorithms as finite procedures (simulations: no objective and no stop
 * test of their own). The inputs are a few symbols long, and the failures inputs that are not numbers where a
 * constructor lets one through. Not part of the public API: `lib/information/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as information from '../lib/information/index.ts'
import { failureFixture, type ObservableCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const joint = [
  [0.3, 0.05],
  [0.25, 0.05],
  [0.05, 0.3],
]
const sources = [
  [
    [0.3, 0.05],
    [0.1, 0.2],
  ],
  [
    [0.05, 0.1],
    [0.1, 0.1],
  ],
]
const channel = [
  [0.9, 0.1],
  [0.2, 0.8],
]
const hamming = [
  [0, 1],
  [1, 0],
]
const lost = [
  [0, Number.NaN],
  [1, 0],
]
const checks = [
  [1, 1, 0, 1, 0, 0],
  [0, 1, 1, 0, 1, 0],
  [1, 0, 0, 0, 1, 1],
  [0, 0, 1, 1, 0, 1],
]
const convolutional = () => information.convolutionalCode([0o7, 0o5])
const spec = { kind: 'static', frequencies: [3, 1] } as const
const message = [0, 0, 1, 0]
const rows = [
  { complexity: 1, modelBits: 1, dataBits: 9, total: 10 },
  { complexity: 2, modelBits: 2, dataBits: 4, total: 6 },
  { complexity: 3, modelBits: 3, dataBits: 3.5, total: 6.5 },
]
const solomon = () => information.reedSolomon(4)
const sent = () => information.rsEncode(solomon(), [1, 2, 3, 4])
const damaged = (positions: readonly number[]) => {
  const word = [...sent()]
  for (const p of positions) word[p] = (word[p] ?? 0) ^ 99
  return word
}

const bounds = {
  'R3.objective': 'it reports the two bounds on the capacity, and a bound has no quantity (README 2.8)',
}
const checking = {
  'R3.objective': 'belief propagation descends no objective',
  'R3.stop': 'it stops when every parity check holds',
}

const solvers: ObservableCase[] = [
  solverCase(
    'informationBottleneckAlgorithm',
    () => information.informationBottleneckAlgorithm(joint, { beta: 5, clusters: 2 }),
    { startOnly: true, steps: 200 },
  ),
  solverCase('brojaAlgorithm', () => information.brojaAlgorithm(sources), {
    steps: 200,
    failure: failureFixture(() =>
      information.brojaAlgorithm([
        [
          [Number.POSITIVE_INFINITY, 1],
          [1, 1],
        ],
        [
          [1, 1],
          [1, 1],
        ],
      ]),
    ),
  }),
  solverCase('rateDistortionAlgorithm', () => information.rateDistortionAlgorithm([0.3, 0.7], hamming, 2), {
    steps: 200,
    failure: failureFixture(() => information.rateDistortionAlgorithm([0.3, 0.7], lost, 2)),
  }),
  solverCase('blahutArimotoAlgorithm', () => information.blahutArimotoAlgorithm(channel), {
    steps: 200,
    skip: bounds,
  }),
  solverCase('beliefPropagationAlgorithm', () => information.beliefPropagationAlgorithm(checks, [2, 2, -1, 2, 2, 2]), {
    skip: checking,
    failure: failureFixture(() => information.beliefPropagationAlgorithm(checks, [Number.NaN, 2, -1, 2, 2, 2])),
  }),
]

const procedures: ObservableCase[] = [
  simulationCase('agglomerativeBottleneckAlgorithm', () => information.agglomerativeBottleneckAlgorithm(joint)),
  simulationCase('arithmeticDecoderAlgorithm', () =>
    information.arithmeticDecoderAlgorithm(information.arithmeticEncode(message, spec), 4, spec),
  ),
  simulationCase('arithmeticEncoderAlgorithm', () => information.arithmeticEncoderAlgorithm(message, spec), {
    steps: 10,
  }),
  simulationCase(
    'bottleneckCurveAlgorithm',
    () => information.bottleneckCurveAlgorithm(joint, [0.5, 2, 8], { clusters: 2, iterations: 50 }),
    { randomSteps: true },
  ),
  simulationCase('huffmanAlgorithm', () => information.huffmanAlgorithm([0.5, 0.25, 0.25])),
  simulationCase('lempelZivComplexityAlgorithm', () => information.lempelZivComplexityAlgorithm('1001111011000010'), {
    steps: 40,
  }),
  simulationCase('lz77Algorithm', () => information.lz77Algorithm('abababcabd')),
  simulationCase('mdlSelectionAlgorithm', () => information.mdlSelectionAlgorithm(rows)),
  simulationCase('prefixEncoderAlgorithm', () =>
    information.prefixEncoderAlgorithm(information.canonicalCode([1, 2, 2]), [0, 2, 1]),
  ),
  simulationCase('rangeDecoderAlgorithm', () =>
    information.rangeDecoderAlgorithm(information.rangeEncode(message, spec), 4, spec),
  ),
  simulationCase('rangeEncoderAlgorithm', () => information.rangeEncoderAlgorithm(message, spec), { steps: 10 }),
  simulationCase('rsDecodeAlgorithm', () => information.rsDecodeAlgorithm(solomon(), damaged([1]))),
  simulationCase('rsDecodeAlgorithm:too many errors', () =>
    information.rsDecodeAlgorithm(solomon(), damaged([0, 1, 2])),
  ),
  simulationCase('viterbiAlgorithm', () => information.viterbiAlgorithm(convolutional(), [1, 1, 1, 0, 0, 0]), {
    failure: failureFixture(() =>
      information.viterbiAlgorithm(convolutional(), [Number.NaN, 1, 1, 0, 0, 0], { decision: 'soft' }),
    ),
  }),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = [...solvers, ...procedures]

/** Exports with no case, and why: none of information's indexed methods is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
