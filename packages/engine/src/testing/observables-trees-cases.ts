/**
 * The table of the observability test of trees: one row per indexed algorithm and estimator, the classic grower, and each
 * function that runs one of the algorithms in a single call. The data are thirty rows of three normal draws with two
 * classes or a linear target, two category codes for the multiway grower and six points for the Bayesian trees. Not part
 * of the public API: `lib/trees/observables.test.ts` reads it, with the exemptions beside it.
 */

import type { LearnData } from '../lib/estimator/index.ts'
import { key, normal } from '../lib/random/index.ts'
import { arange, greater, mod, mul, reshape, stack, toArray, toFlat } from '../lib/tensor/index.ts'
import {
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'
import * as trees from '../lib/trees/index.ts'

const nan = Number.NaN

const x = toArray(normal(key(1), [30, 3])) as number[][]
const two: LearnData = { x, y: x.map((r) => ((r[0] as number) + (r[1] as number) > 0 ? 1 : 0)) }
const one: LearnData = { x, y: x.map((r) => 2 * (r[0] as number) - (r[1] as number)) }
const codes = stack([mod(arange(30), 3), mod(mul(arange(30), 7), 4)], 1)
const categories: LearnData = { x: toArray(codes) as number[][], y: toFlat(greater(mod(arange(30), 3), 1)) }

const limits = {
  splitter: 'best' as const,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all' as const,
  minImpurityDecrease: 0,
}
const gini = { ...limits, criterion: 'gini' as const }
const squared = { ...limits, criterion: 'squared_error' as const }

function grower(data: LearnData, classifier: boolean) {
  const prepared = trees.treeData(data, classifier, 'case')
  const options = classifier ? gini : squared
  const info = {
    task: classifier ? ('classification' as const) : ('regression' as const),
    classes: prepared.classes,
    nFeatures: prepared.x.d,
  }
  return trees.growTreeAlgorithm(trees.splitProblem(prepared, options), options, info)
}

const grown = trees.growTree(trees.treeData(two, true, 'case'), gini).tree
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
const classic = { categorical: [0, 1], minSamplesSplit: 2, minSamplesLeaf: 1, bins: 5 }
const chaid = { ...classic, mode: 'chaid' as const, alphaMerge: 0.05, alphaSplit: 0.05, confidence: 0.25, prune: false }
const c45 = { ...chaid, mode: 'c45' as const, categorical: [], prune: true }

const soft = {
  classifier: true,
  depth: 1,
  temperature: 0.25,
  ridge: 1e-3,
  init: 'oblique' as const,
  maxIterations: 200,
  tol: 1e-6,
}

const points = [[0], [1], [2], [3], [4], [5]]
const leaf = trees.normalGammaLeaf({ m0: 2.5, kappa0: 1, alpha0: 2, beta0: 2 })
const bayes = trees.bayesData(points, [0, 0.1, 0, 5, 5.1, 5], leaf)
const space = trees.treeSpace(bayes, trees.treePrior({ maxDepth: 2 }), trees.quantileRules(points, 5))

// Labels the grown tree did not learn from, so that pruning against them cuts something.
const held: LearnData = { x, y: x.map((r) => ((r[2] as number) > 0 ? 1 : 0)) }
// A step in the target, long enough for the stream to split.
const stream = trees.bayesData(
  toArray(reshape(arange(60), [60, 1])) as number[][],
  toFlat(greater(arange(60), 29)),
  leaf,
)

const counted = 'the fit grows a tree a node at a time: nothing is minimised along it'
const unconcluded = 'tree/search is written when a session concludes: a bare run does not call conclude'
const bare = { 'R1.never-emitted': unconcluded }
const grow = { skip: { 'R3.objective': counted, 'R3.stop': counted } }

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  simulationCase('growTreeAlgorithm', () => grower(two, true), { randomSteps: true, steps: 100, skip: bare }),
  simulationCase('growTreeAlgorithm:regression', () => grower(one, false), {
    randomSteps: true,
    steps: 100,
    skip: bare,
  }),
  simulationCase('hoeffdingTreeAlgorithm', () => trees.hoeffdingTreeAlgorithm(two, hoeffding), { steps: 200 }),
  simulationCase('classicTreeAlgorithm', () => trees.classicTreeAlgorithm(two, c45), { steps: 100 }),
  simulationCase('classicTreeAlgorithm:chaid', () => trees.classicTreeAlgorithm(categories, chaid), { steps: 100 }),
  simulationCase('obliqueGrowAlgorithm', () =>
    trees.obliqueGrowAlgorithm(trees.treeData(two, true, 'case'), { ...trees.obliqueTreeDefaults, maxDepth: 2 }),
  ),
  simulationCase('weakestLinkAlgorithm', () => trees.weakestLinkAlgorithm(grown)),
  simulationCase('reducedErrorAlgorithm', () => trees.reducedErrorAlgorithm(grown, held), { steps: 100 }),
  solverCase('softTreeAlgorithm', () => trees.softTreeAlgorithm(two, soft, key(0)), { steps: 200 }),
  simulationCase('bayesGrowAlgorithm', () => trees.bayesGrowAlgorithm(bayes)),
  simulationCase('streamAlgorithm', () => trees.streamAlgorithm(stream, { batch: 2 })),
  simulationCase('treeSampler', () => trees.treeSampler(space), {
    randomSteps: true,
    failure: failureFixture(() => {
      const lost = trees.bayesData(points, [0, 0.1, nan, 5, 5.1, 5], leaf)
      return trees.treeSampler(trees.treeSpace(lost, trees.treePrior({ maxDepth: 2 }), trees.quantileRules(points, 5)))
    }),
  }),
  estimatorCase('classicTreeClassifier', () => trees.classicTreeClassifier({ mode: 'c45' }), two, grow),
  estimatorCase('decisionTreeClassifier', () => trees.decisionTreeClassifier({ maxDepth: 3 }), two, {
    ...grow,
    randomSteps: true,
  }),
  estimatorCase('decisionTreeRegressor', () => trees.decisionTreeRegressor({ maxDepth: 3 }), one, {
    ...grow,
    randomSteps: true,
  }),
  estimatorCase('extraTreeClassifier', () => trees.extraTreeClassifier({ maxDepth: 3 }), two, {
    ...grow,
    randomSteps: true,
  }),
  estimatorCase('extraTreeRegressor', () => trees.extraTreeRegressor({ maxDepth: 3 }), one, {
    ...grow,
    randomSteps: true,
  }),
  estimatorCase(
    'hoeffdingTreeClassifier',
    () => trees.hoeffdingTreeClassifier({ gracePeriod: 5, delta: 0.3, passes: 5 }),
    two,
    { ...grow, steps: 200 },
  ),
  estimatorCase('obliqueTreeClassifier', () => trees.obliqueTreeClassifier(), two, grow),
  estimatorCase('obliqueTreeRegressor', () => trees.obliqueTreeRegressor(), one, grow),
  estimatorCase('softTreeClassifier', () => trees.softTreeClassifier({ maxIterations: 5 }), two),
  estimatorCase('softTreeRegressor', () => trees.softTreeRegressor({ maxIterations: 5 }), one),
  pathCase(
    'growTree',
    (tracer, policy) => trees.growTree(trees.treeData(two, true, 'case'), gini, { tracer, policy }),
    { skip: bare },
  ),
  pathCase('costComplexityPath', (tracer, policy) => trees.costComplexityPath(grown, { tracer, policy })),
  pathCase('pruneTree', (tracer, policy) => trees.pruneTree(grown, 1, { tracer, policy })),
  pathCase('reducedErrorPrune', (tracer, policy) => trees.reducedErrorPrune(grown, held, { tracer, policy })),
  pathCase('growBayesTree', (tracer, policy) => trees.growBayesTree(bayes, { tracer, policy })),
  pathCase('sampleTrees', (tracer, policy) =>
    trees.sampleTrees(space, { chains: 2, iterations: 20, warmup: 5, thin: 5, tracer, policy }),
  ),
]

/** Indexed algorithms and estimators of the area that no row covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
