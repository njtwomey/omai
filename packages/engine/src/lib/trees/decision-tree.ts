/**
 * The decision tree estimators on the learn contract, built on the iterative base: `decisionTreeClassifier` and
 * `decisionTreeRegressor` (CART as scikit-learn's), and the extremely randomised `extraTreeClassifier` and
 * `extraTreeRegressor`. A fit is a session of the growth algorithm, one node decided per step, so `.method(data)` and
 * `.session(data)` exist beside `.fit`, and `fittedAt(t)` is the tree as it stood after t nodes. The fitted value
 * predicts, gives probabilities, the leaf each row reaches (`apply`), its decision path, the tree as a structure or as
 * text, and the impurity importances.
 */

import type { Json } from '../base/index.ts'
import { categorical, type Distribution, normal } from '../dists/index.ts'
import {
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/bases/observable.ts'
import { type FittedFacts, type LearnData, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { classNamesOf, featureNamesOf } from '../estimator/explained.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, rowsOf } from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import type { Structure } from '../scene/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  arange,
  cast,
  expandDims,
  fromStorage,
  full,
  isnan,
  mul,
  repeat,
  reshape,
  scatter,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  where,
} from '../tensor/index.ts'
import { type ChannelTable, type Contract, derived, type Steps, steps } from '../trace/index.ts'
import {
  TREE_CLASSIFIER_FIT,
  TREE_REGRESSOR_FIT,
  type TreeClassifierFitChannels,
  type TreePathTests,
  type TreePredictChannels,
  type TreeRegressorFitChannels,
  treePredictChannels,
} from './channels.ts'
import type { ClassificationCriterion, Criterion, RegressionCriterion } from './criteria.ts'
import {
  type GrowOptions,
  type GrowPath,
  type GrowState,
  growTreeAlgorithm,
  splitProblem,
  type TreeData,
  type TreeInfo,
  treeData,
  treeOfState,
  treeRecordOf,
} from './grow.ts'
import { costComplexityPath, pruneTree } from './prune.ts'
import { treeContributions } from './shap.ts'
import {
  applyTree,
  exportText,
  type FittedTree,
  leafLabels,
  leafOutputs,
  treeFeatureImportances,
  treeToStructure,
  walkTree,
} from './tree.ts'

/** Hyperparameters of the decision trees (scikit-learn's, with `growth` and `categorical` added). */
export interface DecisionTreeHyper extends GrowOptions {
  /** Minimal cost-complexity pruning (default 0, none). */
  readonly ccpAlpha: number
  /** Indices of the features whose values are category codes (split by subsets). */
  readonly categorical: readonly number[]
}

/** The verbs and facts of a fitted tree. */
export interface TreeVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  /** Categorical leaf proportions (classifiers), or normal with the leaf mean and standard deviation (regressors). */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** The leaf each row reaches. */
  readonly apply: (x: TensorLike) => Int32Array
  /** The nodes each row passes, root to leaf, one row after another. */
  readonly decisionPath: (x: TensorLike) => TreePaths
  /** The tree as a structure for drawing. */
  readonly describe: (features?: readonly string[], classNames?: readonly string[]) => Structure
  readonly exportText: (features?: readonly string[]) => string
  readonly nFeaturesIn: number
  readonly featureImportances: readonly number[]
}

/** The nodes each query passes, root to leaf: those of query `i` are `nodes[offsets[i]]` up to `nodes[offsets[i + 1]]`. */
export interface TreePaths {
  /** Where each query's nodes start, and the total `[queries + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The nodes `[steps]`. */
  readonly nodes: Tensor<'int32'>
}

/** A tree's prediction as steps: the channels of `TreePredictChannels` and the paths of `decisionPath`. */
export interface TreeSteps extends PredictChain<ClassifierAnswers, TreePredictChannels> {
  readonly paths: () => TreePaths
}

/** The tests along each walk: every node but the last, with the query's value there and the side it took. */
function testsOf(
  tree: FittedTree,
  walk: { readonly offsets: Int32Array; readonly nodes: Int32Array },
  x: TensorLike,
): TreePathTests {
  const m = matrixView(x, 'applyTree', { nFeatures: tree.nFeatures, allowNaN: true })
  const offsets = new Int32Array(m.n + 1)
  const node: number[] = []
  const feature: number[] = []
  const threshold: number[] = []
  const value: number[] = []
  const goesLeft: number[] = []
  for (let i = 0; i < m.n; i++) {
    for (let s = walk.offsets[i] as number; s + 1 < (walk.offsets[i + 1] as number); s++) {
      const at = walk.nodes[s] as number
      const f = tree.feature[at] as number
      node.push(at)
      feature.push(f)
      threshold.push((tree.categories[at]?.length ?? 0) > 0 ? Number.NaN : (tree.threshold[at] as number))
      value.push(m.data[i * m.d + f] as number)
      goesLeft.push(walk.nodes[s + 1] === tree.left[at] ? 1 : 0)
    }
    offsets[i + 1] = node.length
  }
  const tests = [node.length]
  return {
    offsets: fromStorage(offsets, [offsets.length], 'int32'),
    node: fromStorage(Int32Array.from(node), tests, 'int32'),
    feature: fromStorage(Int32Array.from(feature), tests, 'int32'),
    threshold: fromStorage(Float64Array.from(threshold), tests, 'float64'),
    value: fromStorage(Float64Array.from(value), tests, 'float64'),
    goesLeft: fromStorage(Uint8Array.from(goesLeft), tests, 'bool'),
  }
}

/**
 * How close each query came to going another way: for every feature, the smallest distance between its value and a
 * threshold it was tested against on its path (`query/path`). A change to one feature by less than that leaves the query
 * on the same path, and so with the same answer.
 *
 * @param path - The tests each query passed.
 * @param nFeatures - The number of features of the tree.
 * @returns `[queries, features]`, `Infinity` where the path compares the feature's value with no threshold.
 * @index function How far each query is from another path down a tree.
 * @example
 * ```ts
 * import { stumpTree, thresholdGaps, treeChain } from 'omai-engine/trees'
 * import { toArray } from 'omai-engine/tensor'
 * const steps = treeChain(stumpTree({ feature: 1, threshold: 0.5, left: 0, right: 1 }))([[7, 0.75]])
 * toArray(thresholdGaps(steps.channels['query/path'](), 2)) // => [[Infinity, 0.25]]
 * ```
 */
export function thresholdGaps(path: TreePathTests, nFeatures: number): Tensor<'float64'> {
  const queries = (path.offsets.shape[0] ?? 1) - 1
  const counts = toFlat(sub(take(path.offsets, arange(1, queries + 1), 0), take(path.offsets, arange(queries), 0)))
  const query = repeat(arange(queries), counts)
  const gap = abs(sub(path.value, path.threshold))
  // A missing value, and a test of category codes, has no distance to a threshold.
  const known = where(isnan(gap), Number.POSITIVE_INFINITY, gap)
  const at = cast(add(mul(query, nFeatures), path.feature), 'int32')
  const none = full([queries * nFeatures], Number.POSITIVE_INFINITY)
  const smallest = scatter(none, expandDims(at, 1), known, 'min')
  return reshape(smallest, [queries, nFeatures]) as Tensor<'float64'>
}

/**
 * How a tree answers a query, once: walk, path, leaf, probabilities, label. The verbs of a fitted tree and its `query`
 * read these steps.
 *
 * @param tree - The tree.
 * @returns The steps over an input, each computed when first asked for and then kept.
 * @example
 * ```ts
 * import { stumpTree, treeChain } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const steps = treeChain(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }))([[0.9]])
 * toFlat(steps.channels['query/leaf']()) // => [2]
 * toFlat(steps.channels['query/path']().node) // => [0]
 * ```
 */
export function treeChain(tree: FittedTree): (x: TensorLike, step?: Steps) => TreeSteps {
  const classifier = tree.task === 'classification'
  return (x, step = steps()) => {
    // The query is read once, whatever is then asked of it.
    const input = step('input', () => {
      const m = matrixView(x, 'applyTree', { nFeatures: tree.nFeatures, allowNaN: true })
      return fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64')
    })
    let walked: ReturnType<typeof walkTree> | undefined
    const walk = (): ReturnType<typeof walkTree> => {
      walked ??= step.span('walk', () => walkTree(tree, input()))
      return walked
    }
    // The leaf is the end of the walk when one was made, and found without keeping the walk otherwise.
    const leaves = step('apply', (): Int32Array => {
      if (walked === undefined) return applyTree(tree, input())
      const { offsets, nodes } = walked
      return Int32Array.from({ length: offsets.length - 1 }, (_, i) => nodes[(offsets[i + 1] as number) - 1] as number)
    })
    const label = step('predicted', () => leafLabels(tree, leaves()))
    const proba = step('proba', () => leafOutputs(tree, leaves()))
    const account = step('account', () => treeContributions([tree], input()))
    return {
      answers: classifier ? { predicted: label, proba } : ({ predicted: label } as TreeSteps['answers']),
      channels: {
        'query/path': step('query/path', () => testsOf(tree, walk(), input())),
        'query/leaf': step('query/leaf', () => {
          const found = leaves()
          return fromStorage(found.slice(), [found.length], 'int32')
        }),
        'query/contributions': step('query/contributions', () => account().contributions),
        'query/baseline': step('query/baseline', () => account().baseline),
      },
      paths: step('paths', () => {
        const { offsets, nodes } = walk()
        return {
          offsets: fromStorage(offsets.slice(), [offsets.length], 'int32'),
          nodes: fromStorage(nodes.slice(), [nodes.length], 'int32'),
        }
      }),
    }
  }
}

/**
 * The verbs of a tree from its arrays (what every tree estimator and ensemble of trees builds on).
 *
 * @param tree - The tree.
 * @param chain - The steps of its predictions (default {@link treeChain}; a model that also answers queries shares one).
 * @returns Predictions, probabilities, apply, decision path, structure, text and importances.
 * @example
 * ```ts
 * import { stumpTree, treeVerbs } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const verbs = treeVerbs(stumpTree({ feature: 0, threshold: 0.5, left: 0, right: 1 }))
 * toFlat(verbs.predict([[0], [1]])) // => [0, 1]
 * toFlat(verbs.decisionPath([[1]]).nodes) // => [0, 2]
 * ```
 */
export function treeVerbs(tree: FittedTree, chain: (x: TensorLike) => TreeSteps = treeChain(tree)): TreeVerbs {
  const classifier = tree.task === 'classification'
  return {
    predict: (x) => chain(x).answers.predicted(),
    ...(classifier ? { predictProba: (x: TensorLike) => chain(x).answers.proba(), classes: tree.classes } : {}),
    predictDistribution: (x) => {
      if (classifier) return categorical({ probs: chain(x).answers.proba() })
      const leaves = chain(x).channels['query/leaf']().data as Int32Array
      const loc = Float64Array.from(leaves, (l) => tree.value[l]?.[0] ?? 0)
      const scale = Float64Array.from(leaves, (l) => Math.sqrt(Math.max(tree.impurity[l] ?? 0, 1e-12)))
      return normal(fromStorage(loc, [loc.length], 'float64'), fromStorage(scale, [scale.length], 'float64'))
    },
    apply: (x) => chain(x).channels['query/leaf']().data as Int32Array,
    decisionPath: (x) => chain(x).paths(),
    describe: (features, classNames) => treeToStructure(tree, features, classNames),
    exportText: (features) => exportText(tree, features),
    nFeaturesIn: tree.nFeatures,
    featureImportances: treeFeatureImportances(tree),
  }
}

/** The paths a tree estimator adds to the base's: the grower's and the two derived records of the tree so far. */
export type TreePath = GrowPath | 'model/structure' | 'model/importances'

/** A tree estimator over its channels: `A` the answers of a query and `F` what a fit can report. */
type ObservableTree<A, F> = ObservableEstimator<
  DecisionTreeHyper,
  GrowState,
  FittedTree,
  TreeVerbs,
  TreePath,
  A,
  F,
  TreePredictChannels
>

/** The classification trees' type: nothing is observed until `withObservables` switches it on. */
export type TreeClassifierEstimator = ObservableTree<ClassifierAnswers, TreeClassifierFitChannels>

/** The regression trees' type. */
export type TreeRegressorEstimator = ObservableTree<RegressorAnswers, TreeRegressorFitChannels>

/** Either of the tree estimators. */
export type TreeEstimator = TreeClassifierEstimator | TreeRegressorEstimator

/** The tree's data and facts, prepared once per dataset. */
interface Prepared {
  readonly data: TreeData
  readonly info: TreeInfo
}

function treeEstimator<A, F>(
  name: string,
  classifier: boolean,
  defaults: DecisionTreeHyper,
  fitChannels: ChannelTable<F>,
): ObservableTree<A, F> {
  const prepared = new WeakMap<LearnData, Prepared>()
  const prepare = (learn: LearnData): Prepared => {
    let p = prepared.get(learn)
    if (p === undefined) {
      const data = treeData(learn, classifier, name)
      p = {
        data,
        info: { task: classifier ? 'classification' : 'regression', classes: data.classes, nFeatures: data.x.d },
      }
      prepared.set(learn, p)
    }
    return p
  }
  const criteria: readonly Criterion[] = classifier
    ? ['gini', 'entropy', 'log_loss', 'gain_ratio']
    : ['squared_error', 'friedman_mse', 'absolute_error', 'poisson']
  return observable<DecisionTreeHyper, GrowState, FittedTree, TreeVerbs, TreePath, A, F, TreePredictChannels>({
    name,
    kind: classifier ? 'classifier' : 'regressor',
    defaults,
    channels: { fit: fitChannels, predict: treePredictChannels(classifier) },
    hyperSpace: (h) =>
      dict({
        criterion: choice(criteria, {
          label: 'criterion',
          description: 'The impurity a split minimises.',
          default: h.criterion,
        }),
        growth: choice(['depth', 'breadth', 'best'] as const, {
          label: 'growth order',
          description: 'Which open node is split next: deepest, shallowest, or the largest impurity decrease.',
          default: h.growth ?? 'depth',
        }),
        minSamplesLeaf: int(1, Math.max(50, h.minSamplesLeaf), {
          default: h.minSamplesLeaf,
          label: 'minimum leaf size',
        }),
        ccpAlpha: real(0, 1, { default: h.ccpAlpha, label: 'pruning alpha' }),
        ...(h.maxDepth === undefined
          ? {}
          : { maxDepth: int(1, Math.max(30, h.maxDepth), { default: h.maxDepth, label: 'maximum depth' }) }),
      }),
    algorithm: (learn, h) => {
      const { data, info } = prepare(learn)
      return growTreeAlgorithm(splitProblem(data, h, h.categorical), h, info)
    },
    params: (state, learn, h) => pruneTree(treeOfState(state, prepare(learn).info), h.ccpAlpha),
    chain: (tree) => treeChain(tree) as unknown as (x: TensorLike, step: Steps) => PredictChain<A, TreePredictChannels>,
    verbs: (tree, _h, chain) =>
      withDefaultScore(
        classifier ? 'classifier' : 'regressor',
        treeVerbs(tree, chain as unknown as (x: TensorLike) => TreeSteps),
      ),
    maxSteps: (_h, learn) => 4 * rowsOf(learn.x) + 10,
    // The grower's channels are declared in `channels`; here are the records derived from the state.
    contract: (learn, h): Contract<GrowState, TreePath> => {
      const { info } = prepare(learn)
      const names = featureNamesOf(learn, info.nFeatures)
      const classNames = info.task === 'classification' ? classNamesOf(learn, info.classes) : undefined
      return {
        'model/structure': derived<GrowState>({
          description: 'the tree grown so far, with the candidate splits kept at each node',
          compute: (state) =>
            treeRecordOf(
              state,
              {
                criterion: h.criterion,
                features: names,
                ...(classNames === undefined ? {} : { classes: classNames }),
              },
              { rows: h.recordRows === true },
            ),
        }),
        'model/importances': derived<GrowState>({
          description: 'the impurity importance of each feature in the tree so far',
          compute: (state) => treeFeatureImportances(pruneTree(treeOfState(state, info), h.ccpAlpha)) as Json,
        }),
      } as Contract<GrowState, TreePath>
    },
    records: (state, learn, h): readonly Exposition[] => {
      if (h.record === 0) return []
      const { info } = prepare(learn)
      const names = featureNamesOf(learn, info.nFeatures)
      const classNames = info.task === 'classification' ? classNamesOf(learn, info.classes) : undefined
      const grown = treeOfState(state, info)
      return [
        treeRecordOf(
          state,
          {
            criterion: h.criterion,
            features: names,
            ...(classNames === undefined ? {} : { classes: classNames }),
          },
          { rows: h.recordRows === true },
        ),
        costComplexityPath(grown),
      ]
    },
  })
}

function growDefaults(hyper: Partial<DecisionTreeHyper>, criterion: Criterion): DecisionTreeHyper {
  return {
    criterion: hyper.criterion ?? criterion,
    splitter: hyper.splitter ?? 'best',
    growth: hyper.growth ?? 'depth',
    ...(hyper.maxDepth === undefined ? {} : { maxDepth: hyper.maxDepth }),
    minSamplesSplit: hyper.minSamplesSplit ?? 2,
    minSamplesLeaf: hyper.minSamplesLeaf ?? 1,
    minWeightFractionLeaf: hyper.minWeightFractionLeaf ?? 0,
    maxFeatures: hyper.maxFeatures ?? 'all',
    ...(hyper.maxLeafNodes === undefined ? {} : { maxLeafNodes: hyper.maxLeafNodes }),
    minImpurityDecrease: hyper.minImpurityDecrease ?? 0,
    ccpAlpha: hyper.ccpAlpha ?? 0,
    categorical: hyper.categorical ?? [],
    ...(hyper.missing === undefined ? {} : { missing: hyper.missing }),
    ...(hyper.maxSurrogates === undefined ? {} : { maxSurrogates: hyper.maxSurrogates }),
    ...(hyper.monotonic === undefined ? {} : { monotonic: hyper.monotonic }),
    ...(hyper.interactions === undefined ? {} : { interactions: hyper.interactions }),
    ...(hyper.record === undefined ? {} : { record: hyper.record }),
    ...(hyper.recordRows === undefined ? {} : { recordRows: hyper.recordRows }),
  }
}

/**
 * A CART classification tree (sklearn.tree.DecisionTreeClassifier), grown by a stepped algorithm, one node decided per
 * step. The session answers the probes `model/structure` (a tree record with the candidates of every node, and its
 * rows with `recordRows`), `model/importances`, `model/params`, `model/predictions` and `model/decision-surface`.
 * Categorical features (`categorical`), missing values (NaN), sample weights and best-first growth (`maxLeafNodes`) are
 * supported, and so are constraints: `monotonic` (per feature 1, -1 or 0; two classes, on the second's probability) and
 * `interactions` (groups of features that may be used together on a path).
 *
 * Nothing is logged unless switched on with `withObservables`. A fit can report `tree/split`, `tree/candidates` (the
 * node's candidate splits: the best five per feature, or every one with `record: 'all'`), `tree/leaves`,
 * `tree/depth`, `tree/impurity`, `eval/accuracy` and `tree/search` (every cut scored at every node, following the
 * tree as grown, before pruning). A query can report `query/path`, `query/leaf`, and what each feature adds to its answer
 * (`query/contributions` with `query/baseline`, Tree SHAP). `catalogue` lists them with their
 * types.
 *
 * @param hyper - Criterion (default gini), splitter, growth order, depth and leaf limits, feature subsampling,
 *   minimum decrease, pruning alpha, categorical features, how many candidates per feature to record (default the
 *   best 5, `'all'` for every one, 0 for none) and whether the record lists each node's rows (`recordRows`).
 * @returns The estimator, with `method(data)` and `session(data)` beside `fit`.
 * @concept decision-trees
 * @index estimator CART classification tree with split criteria and pruning.
 * @example
 * ```ts
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }
 * const fitted = decisionTreeClassifier().fit(data)
 * fitted.params.threshold // => [1.5, -2, -2]
 * toFlat(fitted.predict([[0.2], [2.7]])) // => [0, 1]
 *
 * const observed = decisionTreeClassifier()
 *   .withObservables({ fit: { 'tree/search': true }, predict: { 'query/path': true } })
 *   .fit(data)
 * toFlat(observed.observed['tree/search'].rows) // => [0, 1, 2, 3]
 * toFlat(observed.observed['tree/search'].scores!) // => [1 / 6, 0.5, 1 / 6, Number.NaN]
 * const query = observed.query([[0.2]])
 * toFlat(query.predicted) // => [0]
 * toFlat(query.observed['query/path'].goesLeft) // => [1]
 * ```
 */
export function decisionTreeClassifier(
  hyper: Partial<DecisionTreeHyper & { readonly criterion: ClassificationCriterion | 'gain_ratio' }> = {},
): TreeClassifierEstimator {
  checkOptions('decision-tree-classifier', hyper, {
    ccpAlpha: 'number',
    categorical: 'any',
    criterion: ['gini', 'entropy', 'log_loss', 'gain_ratio'],
    splitter: ['random', 'best'],
    growth: ['depth', 'best', 'breadth'],
    maxDepth: 'number',
    minSamplesSplit: 'number',
    minSamplesLeaf: 'number',
    minWeightFractionLeaf: 'number',
    maxFeatures: 'any',
    maxLeafNodes: 'number',
    minImpurityDecrease: 'number',
    record: 'any',
    recordRows: 'boolean',
    missing: ['direction', 'surrogate'],
    maxSurrogates: 'number',
    monotonic: 'any',
    interactions: 'any',
  })
  return treeEstimator('decision-tree-classifier', true, growDefaults(hyper, 'gini'), TREE_CLASSIFIER_FIT)
}

/**
 * A CART regression tree (sklearn.tree.DecisionTreeRegressor); logging and probes as {@link decisionTreeClassifier},
 * with leaf means as values and `eval/r2` for the training R². `predictDistribution` is normal with each leaf's mean
 * and standard deviation. With `monotonic`, a leaf's value is brought within the bounds the splits above it set.
 *
 * @param hyper - Criterion (default squared error) and the options of {@link decisionTreeClassifier}.
 * @returns The estimator.
 * @concept decision-trees
 * @index estimator CART regression tree.
 * @example
 * ```ts
 * import { decisionTreeRegressor } from 'omai-engine/trees'
 * import { toFlat } from 'omai-engine/tensor'
 * const fitted = decisionTreeRegressor({ maxDepth: 1 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 5, 5] })
 * toFlat(fitted.predict([[0.5], [2.5]])) // => [0, 5]
 *
 * // The targets fall in the middle; a tree told they may not fall keeps its predictions in order.
 * const rising = decisionTreeRegressor({ monotonic: [1] }).fit({ x: [[0], [1], [2], [3]], y: [0, 4, 2, 5] })
 * toFlat(rising.predict([[0], [1], [2], [3]])) // => [0, 3, 3, 5]
 * ```
 */
export function decisionTreeRegressor(
  hyper: Partial<DecisionTreeHyper & { readonly criterion: RegressionCriterion }> = {},
): TreeRegressorEstimator {
  checkOptions('decision-tree-regressor', hyper, {
    ccpAlpha: 'number',
    categorical: 'any',
    criterion: ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
    splitter: ['random', 'best'],
    growth: ['depth', 'best', 'breadth'],
    maxDepth: 'number',
    minSamplesSplit: 'number',
    minSamplesLeaf: 'number',
    minWeightFractionLeaf: 'number',
    maxFeatures: 'any',
    maxLeafNodes: 'number',
    minImpurityDecrease: 'number',
    record: 'any',
    recordRows: 'boolean',
    missing: ['direction', 'surrogate'],
    maxSurrogates: 'number',
    monotonic: 'any',
    interactions: 'any',
  })
  return treeEstimator('decision-tree-regressor', false, growDefaults(hyper, 'squared_error'), TREE_REGRESSOR_FIT)
}

/**
 * An extremely randomised classification tree (sklearn.tree.ExtraTreeClassifier): one random threshold per feature,
 * sqrt(d) features per split.
 *
 * @param hyper - As {@link decisionTreeClassifier} (splitter random, maxFeatures sqrt by default).
 * @returns The estimator.
 * @concept decision-trees
 * @index estimator One extremely randomised classification tree.
 * @example
 * ```ts
 * import { extraTreeClassifier } from 'omai-engine/trees'
 * import { key } from 'omai-engine/random'
 * extraTreeClassifier().fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }, { key: key(0) }).params.task // => 'classification'
 * ```
 */
export function extraTreeClassifier(hyper: Partial<DecisionTreeHyper> = {}): TreeClassifierEstimator {
  checkOptions('extra-tree-classifier', hyper, {
    ccpAlpha: 'number',
    categorical: 'any',
    criterion: [
      'gini',
      'entropy',
      'log_loss',
      'squared_error',
      'friedman_mse',
      'absolute_error',
      'poisson',
      'gain_ratio',
    ],
    splitter: ['random', 'best'],
    growth: ['depth', 'best', 'breadth'],
    maxDepth: 'number',
    minSamplesSplit: 'number',
    minSamplesLeaf: 'number',
    minWeightFractionLeaf: 'number',
    maxFeatures: 'any',
    maxLeafNodes: 'number',
    minImpurityDecrease: 'number',
    record: 'any',
    recordRows: 'boolean',
    missing: ['direction', 'surrogate'],
    maxSurrogates: 'number',
    monotonic: 'any',
    interactions: 'any',
  })
  return treeEstimator(
    'extra-tree-classifier',
    true,
    growDefaults({ splitter: 'random', maxFeatures: 'sqrt', ...hyper }, 'gini'),
    TREE_CLASSIFIER_FIT,
  )
}

/**
 * An extremely randomised regression tree (sklearn.tree.ExtraTreeRegressor): one random threshold per feature, all
 * features per split.
 *
 * @param hyper - As {@link decisionTreeRegressor} (splitter random by default).
 * @returns The estimator.
 * @concept decision-trees
 * @index estimator One extremely randomised regression tree.
 * @example
 * ```ts
 * import { extraTreeRegressor } from 'omai-engine/trees'
 * import { key } from 'omai-engine/random'
 * extraTreeRegressor().fit({ x: [[0], [1], [2], [3]], y: [0, 0, 5, 5] }, { key: key(0) }).params.task // => 'regression'
 * ```
 */
export function extraTreeRegressor(hyper: Partial<DecisionTreeHyper> = {}): TreeRegressorEstimator {
  checkOptions('extra-tree-regressor', hyper, {
    ccpAlpha: 'number',
    categorical: 'any',
    criterion: [
      'gini',
      'entropy',
      'log_loss',
      'squared_error',
      'friedman_mse',
      'absolute_error',
      'poisson',
      'gain_ratio',
    ],
    splitter: ['random', 'best'],
    growth: ['depth', 'best', 'breadth'],
    maxDepth: 'number',
    minSamplesSplit: 'number',
    minSamplesLeaf: 'number',
    minWeightFractionLeaf: 'number',
    maxFeatures: 'any',
    maxLeafNodes: 'number',
    minImpurityDecrease: 'number',
    record: 'any',
    recordRows: 'boolean',
    missing: ['direction', 'surrogate'],
    maxSurrogates: 'number',
    monotonic: 'any',
    interactions: 'any',
  })
  return treeEstimator(
    'extra-tree-regressor',
    false,
    growDefaults({ splitter: 'random', ...hyper }, 'squared_error'),
    TREE_REGRESSOR_FIT,
  )
}
