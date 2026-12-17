import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import * as P from './index.ts'
import { aprioriChannels, eclatChannels, fpGrowthChannels } from './itemsets.ts'
import { gspChannels, prefixSpanChannels } from './sequences.ts'
import { coveringSubgroupChannels } from './subgroups.ts'

const baskets = [[0, 1, 2], [0, 1], [0, 2], [1, 2], [0, 1, 2, 3], [3], [0, 1], [2, 3]]
const sequences = [
  [[0], [1, 2], [3]],
  [[0, 1], [2], [3]],
  [[0], [3], [1]],
  [[1], [2], [0]],
  [[0], [1], [2], [3]],
]
const selectors = [
  { name: 'a', covers: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] },
  { name: 'b', covers: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0] },
]
const positive = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]

describeAlgorithmChannels([
  algorithmRow(() => P.aprioriAlgorithm(baskets, { minSupport: 0.25 }), aprioriChannels, 10),
  algorithmRow(() => P.fpGrowthAlgorithm(baskets, { minSupport: 0.25 }), fpGrowthChannels, 60),
  algorithmRow(() => P.eclatAlgorithm(baskets, { minSupport: 0.25 }), eclatChannels, 60),
  algorithmRow(() => P.prefixSpanAlgorithm(sequences, { minSupport: 0.4 }), prefixSpanChannels, 60),
  algorithmRow(() => P.gspAlgorithm(sequences, { minSupport: 0.4 }), gspChannels, 20),
  algorithmRow(() => P.cn2SdAlgorithm(selectors, positive, { rules: 4 }), coveringSubgroupChannels, 20),
  algorithmRow(() => P.aprioriSdAlgorithm(selectors, positive, { rules: 4 }), coveringSubgroupChannels, 20),
])
