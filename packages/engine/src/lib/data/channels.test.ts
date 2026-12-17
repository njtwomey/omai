import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { streamAlgorithm } from './index.ts'
import { streamChannels } from './streams.ts'

describeAlgorithmChannels([
  algorithmRow(() => streamAlgorithm({ length: 6, drift: 'abrupt', points: [3], batch: 4 }), streamChannels, 30),
])
