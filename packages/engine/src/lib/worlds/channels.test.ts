import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { mazeChannels } from './generators.ts'
import { caveAlgorithm, mazeAlgorithm } from './index.ts'
import { caveChannels } from './levels.ts'

describeAlgorithmChannels([
  algorithmRow(() => mazeAlgorithm({ rows: 4, cols: 4, algorithm: 'backtracker' }), mazeChannels, 60),
  algorithmRow(() => caveAlgorithm({ rows: 10, cols: 12 }), caveChannels, 8),
])
