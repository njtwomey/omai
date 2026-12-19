import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { rowsAlgorithm } from './_classify.ts'
import { stagedAlgorithm } from './_staged.ts'
import { problemCounterChannels, rowsCounterChannels } from './channels.ts'
import { nearestCentroid } from './neighbours.ts'

const x = [[0], [1], [2], [3], [4], [5]]
const labels = [0, 0, 1, 1, 2, 2]

describeAlgorithmChannels([
  algorithmRow(() => rowsAlgorithm('rows', x.length), rowsCounterChannels, 10),
  algorithmRow(
    () =>
      stagedAlgorithm(nearestCentroid(), {
        name: 'staged',
        plan: () => ({ classes: 3 }),
        total: (plan) => plan.classes,
        stage: (_plan, index) => ({ x, y: labels.map((c) => (c === index ? 1 : 0)) }),
      }),
    problemCounterChannels,
    10,
  ),
])
