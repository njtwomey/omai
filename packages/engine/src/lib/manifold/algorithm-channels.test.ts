import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { distanceMatrix } from '../distances/index.ts'
import { key } from '../random/index.ts'
import { add, arange, cos, greater, mul, sin, stack, toArray, where } from '../tensor/index.ts'
import * as M from './index.ts'
import { classicalMdsChannels, smacofChannels } from './mds.ts'
import { pacmapChannels } from './pacmap.ts'
import { perplexityCalibrationChannels } from './perplexity.ts'
import { somChannels } from './som.ts'
import { trimapChannels } from './trimap.ts'
import { tsneChannels } from './tsne.ts'
import { umapChannels } from './umap.ts'

const i = arange(24)
const group = where(greater(i, 11), 1, 0)
const x = stack(
  [add(mul(group, 5), sin(mul(i, 1.3))), add(mul(group, 5), cos(mul(i, 0.7))), add(mul(group, 5), sin(mul(i, 2.9)))],
  1,
)
const rows = toArray(x) as number[][]
const start = rows.map((r) => [(r[0] ?? 0) * 0.01, (r[1] ?? 0) * 0.01])
const grid = Array.from({ length: 9 }, (_, u) => rows[(u * 5) % 24] as number[])
const d = distanceMatrix(x, 'euclidean').data
const pairs = () => M.pacmapPairs(x, key(0), { nNeighbors: 5 })
const picked = () => M.trimapTriplets(x, key(0), { nInliers: 5, nOutliers: 3, nRandom: 2 })
const trimap = (options: M.TrimapOptions) => {
  const { triplets, weights } = picked()
  return M.trimapAlgorithm(triplets, weights, start, options)
}
const fuzzy = () => M.fuzzySimplicialSet(x, 5).weights

describeAlgorithmChannels([
  algorithmRow(() => M.smacofAlgorithm(d, start), smacofChannels, 60),
  algorithmRow(() => M.classicalMdsAlgorithm(d, 24, 2), classicalMdsChannels, 1),
  algorithmRow(
    () => M.perplexityCalibrationAlgorithm([0, 1, 4, 9, 16], 2, { self: 0 }),
    perplexityCalibrationChannels,
    8,
  ),
  algorithmRow(() => M.pacmapAlgorithm(pairs(), start, { phases: [10, 10, 20] }), pacmapChannels, 50),
  algorithmRow(() => M.somAlgorithm(x, grid, [3, 3], { epochs: 5 }), somChannels, 10),
  algorithmRow(() => trimap({ nIters: 40 }), trimapChannels, 50),
  algorithmRow(
    () =>
      M.tsneAlgorithm(M.jointProbabilities(x, 5).p, start, {
        learningRate: 50,
        exaggerationIter: 25,
      }),
    tsneChannels,
    60,
  ),
  algorithmRow(() => M.umapAlgorithm(fuzzy(), start, { a: 1.6, b: 0.9, nEpochs: 30 }), umapChannels, 40),
])
