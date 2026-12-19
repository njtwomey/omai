import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { defineEstimator, matrixView, NOTHING_TO_OBSERVE } from '../estimator/index.ts'
import { tensor } from '../tensor/index.ts'
import { adversarialDebiasingChannels, gerryFairChannels } from './fair-classifiers.ts'
import { exponentiatedGradientChannels, gridReductionChannels } from './in-processing.ts'
import * as fairness from './index.ts'
import { fairRepresentationChannels } from './preprocessing.ts'

const x = [[0], [1], [2], [3], [0.5], [1.5], [2.5], [3.5], [0.2], [1.2], [2.2], [3.2]]
const labels = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
const groups = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
const data = { x, labels, groups }
const two = x.map((row, i) => [row[0] as number, groups[i] as number])
const stump = defineEstimator(
  {
    name: 'stump',
    kind: 'classifier',
    channels: NOTHING_TO_OBSERVE,
    fit: (d) => {
      const m = matrixView(d.x, 'stump')
      let s = 0
      for (let i = 0; i < m.n; i++) s += m.data[i * m.d] ?? 0
      return { t: s / m.n }
    },
    methods: (p) => ({
      classes: [0, 1],
      predict: (z) => {
        const m = matrixView(z, 'stump')
        return tensor(Array.from({ length: m.n }, (_, i) => ((m.data[i * m.d] ?? 0) > p.t ? 1 : 0)))
      },
    }),
  },
  {},
)

describeAlgorithmChannels([
  algorithmRow(() => fairness.adversarialDebiasingAlgorithm(two, labels, groups), adversarialDebiasingChannels, 12),
  algorithmRow(
    () =>
      fairness.gerryFairAlgorithm(
        two,
        two.map((row) => [row[1] as number]),
        labels,
        { iterations: 6 },
      ),
    gerryFairChannels,
    30,
  ),
  algorithmRow(
    () => fairness.exponentiatedGradientAlgorithm(stump, data, { iterations: 8 }),
    exponentiatedGradientChannels,
    30,
  ),
  algorithmRow(() => fairness.gridReductionAlgorithm(stump, data, { gridSize: 5 }), gridReductionChannels, 30),
  algorithmRow(
    () => fairness.fairRepresentationAlgorithm(x, labels, groups, { prototypes: 2 }),
    fairRepresentationChannels,
    30,
  ),
])
