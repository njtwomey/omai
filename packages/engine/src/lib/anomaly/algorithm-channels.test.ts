import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../tensor/index.ts'
import * as A from './index.ts'
import { forestChannels } from './isolation.ts'
import { cofChannels, knnChannels, lofChannels } from './neighbours.ts'

const i = arange(30)
const far = where(greater(i, 27), 8, 0)
const x = stack([add(sin(mul(i, 1.3)), far), add(cos(mul(i, 0.7)), far)], 1)

describeAlgorithmChannels([
  algorithmRow(() => A.isolationForestAlgorithm(x, { nEstimators: 5, maxSamples: 16 }), forestChannels, 5),
  algorithmRow(() => A.extendedIsolationForestAlgorithm(x, { nEstimators: 5, maxSamples: 16 }), forestChannels, 5),
  algorithmRow(() => A.lofAlgorithm(x, { nNeighbors: 5 }), lofChannels, 3),
  algorithmRow(() => A.cofAlgorithm(x, { nNeighbors: 5 }), cofChannels, 3),
  algorithmRow(() => A.knnAlgorithm(x, { nNeighbors: 5 }), knnChannels, 2),
  algorithmRow(
    () => A.compareDetectorsAlgorithm({ ecod: A.ecod(), hbos: A.hbos() }, { x, y: greater(i, 27) }),
    A.detectorComparisonChannels,
    2,
  ),
])
