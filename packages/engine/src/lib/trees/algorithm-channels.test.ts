import { describe, expect, it } from 'vitest'
import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import type { LearnData } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { arange, greater, mod, mul, reshape, stack, toArray, toFlat } from '../tensor/index.ts'
import { observedRun, policies, readChannel, recorder, runAlgorithm } from '../trace/index.ts'
import { bayesGrowChannels } from './bayesian/grow.ts'
import { treeSamplerChannels } from './bayesian/sampler.ts'
import { streamChannels } from './bayesian/stream.ts'
import { CLASSIC_FIT, HOEFFDING_FIT, TREE_GROW } from './channels.ts'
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

const codes = stack([mod(arange(30), 3), mod(mul(arange(30), 7), 4)], 1)
const categories: LearnData = { x: toArray(codes) as number[][], y: toFlat(greater(mod(arange(30), 3), 1)) }
const hoeffding = {
  gracePeriod: 5,
  delta: 0.3,
  tieThreshold: 0.05,
  criterion: 'entropy' as const,
  nSplitPoints: 10,
  minBranchFraction: 0.01,
  categorical: [],
  passes: 5,
}
const chaid = {
  categorical: [0, 1],
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  bins: 5,
  mode: 'chaid' as const,
  alphaMerge: 0.05,
  alphaSplit: 0.05,
  confidence: 0.25,
  prune: false,
}

const grower = (classifier: boolean, constraints: Partial<trees.GrowOptions> = {}) => {
  const options = { ...(classifier ? gini : { ...limits, criterion: 'squared_error' as const }), ...constraints }
  const data = trees.treeData(two, classifier, 'case')
  const info = {
    task: classifier ? ('classification' as const) : ('regression' as const),
    classes: data.classes,
    nFeatures: 3,
  }
  return trees.growTreeAlgorithm(trees.splitProblem(data, options), options, info)
}

describeAlgorithmChannels([
  // The growers already write through the tables their estimators have. Multiway merges are written in chaid mode only,
  // and the bounds, refused cuts and allowed features only under constraints.
  algorithmRow(() => grower(true), TREE_GROW, 100, [
    () => grower(false),
    () => grower(true, { monotonic: [1, 1, 0], interactions: [[0, 1]] }),
  ]),
  algorithmRow(() => trees.classicTreeAlgorithm(categories, chaid), CLASSIC_FIT, 100),
  algorithmRow(() => trees.hoeffdingTreeAlgorithm(two, hoeffding), HOEFFDING_FIT, 200),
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

describe('the split search of a grower', () => {
  it('is given by observedRun, the same as by a run that concludes by hand', () => {
    const algorithm = grower(true)
    const out = observedRun(algorithm, TREE_GROW, { 'tree/search': true }, { maxSteps: 100 })
    const tape = recorder()
    runAlgorithm(grower(true), { maxSteps: 100, tracer: tape, policy: policies.debug, conclude: true })
    expect(out.observed['tree/search']).toEqual(readChannel(tape.run(), TREE_GROW, 'tree/search'))
  })
})
