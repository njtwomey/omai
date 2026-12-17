import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import type { LearnData } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { arange, greater, reshape, toArray, toFlat } from '../tensor/index.ts'
import { bayesGrowChannels } from './bayesian/grow.ts'
import { treeSamplerChannels } from './bayesian/sampler.ts'
import { streamChannels } from './bayesian/stream.ts'
import * as trees from './index.ts'
import { obliqueGrowChannels } from './oblique.ts'
import { reducedErrorChannels, weakestLinkChannels } from './prune.ts'
import { softTreeChannels } from './soft-tree.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const two: LearnData = { x, y: x.map((r) => ((r[0] as number) + (r[1] as number) > 0 ? 1 : 0)) }
const limits = {
  splitter: 'best' as const,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all' as const,
  minImpurityDecrease: 0,
}
const gini = { ...limits, criterion: 'gini' as const }
const grown = trees.growTree(trees.treeData(two, true, 'case'), gini).tree
const soft = {
  classifier: true,
  depth: 1,
  temperature: 0.25,
  ridge: 1e-3,
  init: 'oblique' as const,
  maxIter: 200,
  tol: 1e-6,
}
const points = [[0], [1], [2], [3], [4], [5]]
const leaf = trees.normalGammaLeaf({ m0: 2.5, kappa0: 1, alpha0: 2, beta0: 2 })
const bayes = trees.bayesData(points, [0, 0.1, 0, 5, 5.1, 5], leaf)
const space = trees.treeSpace(bayes, trees.treePrior({ maxDepth: 2 }), trees.quantileRules(points, 5))
const held: LearnData = { x, y: x.map((r) => ((r[2] as number) > 0 ? 1 : 0)) }
const stream = trees.bayesData(
  toArray(reshape(arange(60), [60, 1])) as number[][],
  toFlat(greater(arange(60), 29)),
  leaf,
)

describeAlgorithmChannels([
  algorithmRow(
    () => trees.obliqueGrowAlgorithm(trees.treeData(two, true, 'case'), { ...trees.obliqueTreeDefaults, maxDepth: 2 }),
    obliqueGrowChannels,
    30,
  ),
  algorithmRow(() => trees.weakestLinkAlgorithm(grown), weakestLinkChannels, 30),
  algorithmRow(() => trees.reducedErrorAlgorithm(grown, held), reducedErrorChannels, 60),
  algorithmRow(() => trees.softTreeAlgorithm(two, soft, key(0)), softTreeChannels, 60),
  algorithmRow(() => trees.bayesGrowAlgorithm(bayes), bayesGrowChannels, 30),
  algorithmRow(() => trees.treeSampler(space), treeSamplerChannels, 30),
  algorithmRow(() => trees.streamAlgorithm(stream, { batch: 2 }), streamChannels, 30),
])
