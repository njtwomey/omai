import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { arange, cos, mul, sin, stack } from '../tensor/index.ts'
import { randomTreesEmbeddingChannels } from './forest.ts'
import * as E from './index.ts'

const i = arange(24)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const unlabelled = { x }

describeAlgorithmChannels([
  algorithmRow(
    () => E.randomTreesEmbeddingAlgorithm(unlabelled, { nEstimators: 3, maxDepth: 2, minSamplesSplit: 2 }),
    randomTreesEmbeddingChannels,
    30,
  ),
])
