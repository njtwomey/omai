import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import {
  agglomerativeBottleneckChannels,
  bottleneckCurveChannels,
  informationBottleneckChannels,
} from './bottleneck.ts'
import { blahutArimotoChannels } from './channels.ts'
import { lempelZivComplexityChannels } from './complexity.ts'
import { viterbiChannels } from './convolutional.ts'
import { lz77Channels } from './dictionary-coding.ts'
import * as information from './index.ts'
import { beliefPropagationChannels } from './ldpc.ts'
import { mdlSelectionChannels } from './mdl.ts'
import { brojaChannels } from './partial-information.ts'
import { rateDistortionChannels } from './rate-distortion.ts'
import { rsDecodeChannels } from './reed-solomon.ts'
import { huffmanChannels, prefixEncoderChannels } from './source-coding.ts'
import { arithmeticEncoderChannels, rangeEncoderChannels, streamDecoderChannels } from './stream-coding.ts'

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
const hamming = [
  [0, 1],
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

describeAlgorithmChannels([
  algorithmRow(() => information.brojaAlgorithm(sources), brojaChannels, 200),
  algorithmRow(
    () => information.informationBottleneckAlgorithm(joint, { beta: 5, clusters: 2 }),
    informationBottleneckChannels,
    60,
  ),
  algorithmRow(
    () => information.bottleneckCurveAlgorithm(joint, [0.5, 2, 8], { clusters: 2, iterations: 50 }),
    bottleneckCurveChannels,
    30,
  ),
  algorithmRow(() => information.agglomerativeBottleneckAlgorithm(joint), agglomerativeBottleneckChannels, 30),
  algorithmRow(() => information.lempelZivComplexityAlgorithm('1001111011000010'), lempelZivComplexityChannels, 40),
  algorithmRow(() => information.viterbiAlgorithm(convolutional(), [1, 1, 1, 0, 0, 0]), viterbiChannels, 30),
  algorithmRow(() => information.lz77Algorithm('abababcabd'), lz77Channels, 30),
  algorithmRow(
    () => information.beliefPropagationAlgorithm(checks, [2, 2, -1, 2, 2, 2]),
    beliefPropagationChannels,
    30,
  ),
  algorithmRow(() => information.mdlSelectionAlgorithm(rows), mdlSelectionChannels, 30),
  algorithmRow(() => information.rateDistortionAlgorithm([0.3, 0.7], hamming, 2), rateDistortionChannels, 60),
  algorithmRow(() => information.rsDecodeAlgorithm(solomon(), damaged([1])), rsDecodeChannels, 30),
  algorithmRow(() => information.huffmanAlgorithm([0.5, 0.25, 0.25]), huffmanChannels, 30),
  algorithmRow(
    () =>
      information.blahutArimotoAlgorithm([
        [0.9, 0.1],
        [0.2, 0.8],
      ]),
    blahutArimotoChannels,
    30,
  ),
  algorithmRow(
    () => information.prefixEncoderAlgorithm(information.canonicalCode([1, 2, 2]), [0, 2, 1]),
    prefixEncoderChannels,
    30,
  ),
  algorithmRow(() => information.arithmeticEncoderAlgorithm(message, spec), arithmeticEncoderChannels, 10),
  algorithmRow(() => information.rangeEncoderAlgorithm(message, spec), rangeEncoderChannels, 10),
  algorithmRow(
    () => information.arithmeticDecoderAlgorithm(information.arithmeticEncode(message, spec), 4, spec),
    streamDecoderChannels,
    30,
  ),
  algorithmRow(
    () => information.rangeDecoderAlgorithm(information.rangeEncode(message, spec), 4, spec),
    streamDecoderChannels,
    30,
  ),
])
