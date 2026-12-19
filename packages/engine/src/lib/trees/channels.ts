/**
 * What the trees can report: while growing, each node's decision and candidates, the size, impurity and training
 * score of the tree so far, and the whole split search of CART; for a query, the tests each row passed and the leaf it
 * reached. The classic (ID3, C4.5, CHAID), Hoeffding, oblique and soft trees have their own tables below.
 * The interfaces give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The channels of the decision trees.
 */

import type { TreeRecord } from '../exposition/index.ts'
import { type SolverChannels, solverChannels } from '../optim/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type ValueTypeFor,
  valueTypes,
  withRole,
} from '../trace/index.ts'
import type { SplitSearchNode } from './search.ts'

/** The node just decided, as `tree/split` reports it: a leaf, or its test and children. */
export type TreeSplit =
  | {
      /** The node's id in the finished tree. */
      readonly node: number
      readonly depth: number
      readonly samples: number
      readonly impurity: number
      readonly leaf: true
    }
  | {
      readonly node: number
      readonly depth: number
      readonly samples: number
      readonly impurity: number
      readonly leaf: false
      readonly feature: number
      readonly threshold: number
      readonly decrease: number
      /** The birth ids of the children (the final ids for depth-first and best-first growth differ only in order). */
      readonly left: number
      readonly right: number
    }

/** The range a node's value had to lie in: a mean, or the probability of a classifier's second class. */
export interface NodeBounds {
  readonly lower: number
  readonly upper: number
}

/** The fit channels of every tree but its training score. */
export interface TreeGrowChannels {
  readonly 'tree/split': Stepped<readonly TreeSplit[]>
  /** Candidate splits of the node: rows of feature, threshold, left and right impurity, decrease. */
  readonly 'tree/candidates': Stepped<readonly Tensor<'float64'>[]>
  readonly 'tree/leaves': Stepped<Tensor<'int32'>>
  readonly 'tree/depth': Stepped<Tensor<'int32'>>
  readonly 'tree/impurity': Stepped<Tensor<'float64'>>
  /** The whole split search, following the tree, before pruning. */
  readonly 'tree/search': SplitSearchNode
  /** The range the node's value had to lie in (infinite where nothing bounds it). */
  readonly 'tree/bounds': Stepped<readonly NodeBounds[]>
  /** The cuts the monotonic constraints refused at the node. */
  readonly 'tree/refused': Stepped<Tensor<'int32'>>
  /** The features the node could split on `[allowed]`. */
  readonly 'tree/allowed': Stepped<readonly Tensor<'int32'>[]>
}

/** What the fit of a classification tree can report. */
export interface TreeClassifierFitChannels extends TreeGrowChannels {
  readonly 'eval/accuracy': Stepped<Tensor<'float64'>>
}

/** What the fit of a regression tree can report. */
export interface TreeRegressorFitChannels extends TreeGrowChannels {
  readonly 'eval/r2': Stepped<Tensor<'float64'>>
}

/**
 * The tests each query passed on its way to a leaf, one row after another: those of query `i` are the entries
 * `offsets[i]` up to `offsets[i + 1]`, root first.
 */
export interface TreePathTests {
  /** Where each query's tests start, and the total `[queries + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The node of each test `[tests]`. */
  readonly node: Tensor<'int32'>
  /** The feature tested `[tests]`. */
  readonly feature: Tensor<'int32'>
  /** The threshold (NaN for a test of category codes) `[tests]`. */
  readonly threshold: Tensor<'float64'>
  /** The query's value of the feature, NaN when missing `[tests]`. */
  readonly value: Tensor<'float64'>
  /** The side taken `[tests]`: `true` for left (a missing value goes by a surrogate split or the node's rule). */
  readonly goesLeft: Tensor<'bool'>
}

/** Where a query of a tree walked. */
export interface TreeWalkChannels {
  readonly 'query/path': TreePathTests
  /** The leaf each query reaches `[queries]`. */
  readonly 'query/leaf': Tensor<'int32'>
}

/** What each feature adds to a query's answer, of a tree, a forest or a boosted ensemble. */
export interface TreeAccountChannels {
  /** By Tree SHAP: `[queries, features]`, or `[queries, features, outputs]` with several outputs. */
  readonly 'query/contributions': Tensor<'float64'>
  /** What the contributions are added to, the answer before any feature is known `[outputs]`. */
  readonly 'query/baseline': Tensor<'float64'>
}

/**
 * The declarations of the account of a query, for answers of a given shape.
 *
 * @param of - What the contributions add up to.
 * @param outputs - The axis of the outputs, when the answer has more than one (default none).
 * @returns The two channels.
 * @example
 * ```ts
 * import { treeAccountChannels } from 'omai-engine/trees'
 * treeAccountChannels('the probability of each class', 'classes')['query/contributions'].written // => 'once'
 * ```
 */
export function treeAccountChannels(of: string, outputs?: string): ChannelTable<TreeAccountChannels> {
  const shares = ['queries', 'features', ...(outputs === undefined ? [] : [outputs])]
  return {
    'query/contributions': onceChannel(`what each feature adds to ${of} (Tree SHAP)`, valueTypes.float64(shares)),
    'query/baseline': onceChannel(`${of} before any feature is known`, valueTypes.float64([outputs ?? 'outputs'])),
  }
}

const CANDIDATE_TYPE = valueTypes.record({
  feature: valueTypes.integer('the feature'),
  threshold: valueTypes.real('the threshold'),
  impurityLeft: valueTypes.real('impurity of the left child'),
  impurityRight: valueTypes.real('impurity of the right child'),
  decrease: valueTypes.real('the weighted decrease of impurity'),
  categories: valueTypes.optional(valueTypes.list(valueTypes.integer(), 'the category codes sent left')),
  missingLeft: valueTypes.optional(valueTypes.flag('whether a missing value goes left')),
  score: valueTypes.optional(valueTypes.real('the score the split was ranked by')),
})

const SPLIT_TYPE = valueTypes.record({
  feature: valueTypes.integer('the feature tested'),
  threshold: valueTypes.real('the threshold (rows at or below it go left)'),
  left: valueTypes.integer('the left child'),
  right: valueTypes.integer('the right child'),
  categories: valueTypes.optional(valueTypes.list(valueTypes.integer(), 'the category codes sent left')),
  missingLeft: valueTypes.optional(valueTypes.flag('whether a missing value goes left')),
  surrogates: valueTypes.optional(
    valueTypes.list(
      valueTypes.record({
        feature: valueTypes.integer('the feature of the surrogate'),
        threshold: valueTypes.real('its threshold'),
        flip: valueTypes.flag('whether the test is reversed'),
        agreement: valueTypes.real('the share of rows it sends the way the split does'),
        association: valueTypes.real("Breiman's measure of association"),
      }),
      'the surrogate splits, best first',
    ),
  ),
  branches: valueTypes.optional(
    valueTypes.list(
      valueTypes.record({
        child: valueTypes.integer('the child'),
        categories: valueTypes.list(valueTypes.integer(), 'the category codes it takes'),
      }),
      'the branches of a multiway split',
    ),
  ),
})

/**
 * The value type of a tree's exposition record (`TreeRecord`), for a channel that carries a whole tree: its criterion,
 * features and classes, and every node with its parent, depth, training rows, value, impurity, candidates and split.
 *
 * @example
 * ```ts
 * import { TREE_RECORD_TYPE } from 'omai-engine/trees'
 * TREE_RECORD_TYPE.kind // => 'record'
 * ```
 */
export const TREE_RECORD_TYPE: ValueTypeFor<TreeRecord> = valueTypes.record(
  {
    kind: valueTypes.text('always tree'),
    criterion: valueTypes.text('the impurity the splits minimised'),
    features: valueTypes.list(valueTypes.text(), 'the feature names'),
    classes: valueTypes.optional(valueTypes.list(valueTypes.text(), 'the class names of a classifier')),
    nodes: valueTypes.list(
      valueTypes.record({
        id: valueTypes.integer('node id'),
        parent: valueTypes.nullable(valueTypes.integer('the parent node'), 'the parent node, null at the root'),
        depth: valueTypes.integer('depth of the node'),
        samples: valueTypes.integer('training rows at the node'),
        rows: valueTypes.optional(valueTypes.list(valueTypes.integer(), 'the training rows at the node')),
        value: valueTypes.list(valueTypes.real(), 'class counts, or the mean target'),
        impurity: valueTypes.real('impurity of the node'),
        candidates: valueTypes.list(CANDIDATE_TYPE, 'the candidate splits kept'),
        split: valueTypes.optional(SPLIT_TYPE),
        order: valueTypes.integer('when the node was grown'),
      }),
      'every node, root first',
    ),
  },
  'a tree record',
)

/** What a query of a tree can report. */
export interface TreePredictChannels extends TreeWalkChannels, TreeAccountChannels {}

const COMMON = {
  node: valueTypes.integer('node id'),
  depth: valueTypes.integer('depth of the node'),
  samples: valueTypes.integer('training rows at the node'),
  impurity: valueTypes.real('impurity of the node'),
  leaf: valueTypes.flag('whether the node is a leaf'),
}

const SPLIT = valueTypes.either(
  'leaf',
  valueTypes.record(COMMON),
  valueTypes.record({
    ...COMMON,
    feature: valueTypes.integer('feature index'),
    threshold: valueTypes.real('cut'),
    decrease: valueTypes.real('weighted impurity decrease'),
    left: valueTypes.integer('left child'),
    right: valueTypes.integer('right child'),
  }),
)

const SEARCH = valueTypes.record({
  rows: valueTypes.int32(['n'], 'training rows that reached the node'),
  scores: valueTypes.nullable(valueTypes.float64(['n', 'features'], 'impurity decrease of the cut at each value')),
  rank: valueTypes.nullable(
    valueTypes.float64(['n', 'features'], 'what the splitter ranked the cuts by, when not the decrease'),
  ),
  subsets: valueTypes.nullable(
    valueTypes.record({
      feature: valueTypes.int32(['cuts']),
      offsets: valueTypes.int32(['cuts + 1']),
      codes: valueTypes.float64(['codes']),
      decrease: valueTypes.float64(['cuts']),
      rank: valueTypes.nullable(valueTypes.float64(['cuts'])),
    }),
    'splits by subsets of category codes',
  ),
  chosen: valueTypes.nullable(
    valueTypes.record({
      feature: valueTypes.integer(),
      threshold: valueTypes.real(),
      decrease: valueTypes.real(),
      categories: valueTypes.nullable(valueTypes.float64(['categories'])),
    }),
    'the split taken, null at a leaf',
  ),
  left: valueTypes.nullable(valueTypes.self(), 'the search below the left child, null at a leaf'),
  right: valueTypes.nullable(valueTypes.self(), 'the search below the right child, null at a leaf'),
})

const GROW: ChannelTable<TreeGrowChannels> = {
  'tree/split': stepChannel('the node just decided: its test and children, or that it is a leaf', SPLIT),
  'tree/candidates': stepChannel(
    'the candidate splits kept for the node (record): feature, threshold, left and right impurity, decrease',
    valueTypes.float64(['candidates', 5]),
  ),
  'tree/leaves': stepChannel('leaves so far', valueTypes.integer()),
  'tree/depth': stepChannel('depth of the deepest node so far', valueTypes.integer()),
  'tree/impurity': stepChannel('weighted impurity of the leaves', valueTypes.real(), 'lower'),
  'tree/search': onceChannel(
    'every cut scored at every node, following the tree as grown, before cost-complexity pruning',
    SEARCH,
  ),
  'tree/bounds': onlyWhen(
    'monotonic constraints',
    stepChannel(
      'the range the node’s value had to lie in (a mean, or the second class’s probability); infinite when free',
      valueTypes.record({ lower: valueTypes.real(), upper: valueTypes.real() }),
    ),
  ),
  'tree/refused': onlyWhen(
    'monotonic constraints',
    stepChannel('the cuts the monotonic constraints refused at the node', valueTypes.integer()),
  ),
  'tree/allowed': onlyWhen(
    'interaction constraints',
    stepChannel('the features the node could split on', valueTypes.int32(['allowed'])),
  ),
}

/** The fit channels of a classification tree. */
export const TREE_CLASSIFIER_FIT: ChannelTable<TreeClassifierFitChannels> = {
  ...GROW,
  'eval/accuracy': stepChannel('training accuracy of the tree so far', valueTypes.real(), 'higher'),
}

/** The fit channels of a regression tree. */
export const TREE_REGRESSOR_FIT: ChannelTable<TreeRegressorFitChannels> = {
  ...GROW,
  'eval/r2': stepChannel('training R² of the tree so far', valueTypes.real(), 'higher'),
}

/** What the grower writes: both training scores are declared, and it writes the one of its task. */
export const TREE_GROW: ChannelTable<TreeClassifierFitChannels & TreeRegressorFitChannels> = {
  ...TREE_CLASSIFIER_FIT,
  ...TREE_REGRESSOR_FIT,
}

/** The channels of the walk of a query down a tree. */
export const TREE_PREDICT: ChannelTable<TreeWalkChannels> = {
  'query/path': onceChannel(
    'the tests each query passed, root first',
    valueTypes.record({
      offsets: valueTypes.int32(['queries + 1'], 'where the tests of each query start'),
      node: valueTypes.int32(['tests'], 'node of each test'),
      feature: valueTypes.int32(['tests'], 'feature tested'),
      threshold: valueTypes.float64(['tests'], 'threshold, NaN for a test of category codes'),
      value: valueTypes.float64(['tests'], 'the value of the query, NaN when missing'),
      goesLeft: valueTypes.bool(['tests'], 'the side taken'),
    }),
  ),
  'query/leaf': onceChannel('the leaf each query reaches', valueTypes.int32(['queries'])),
}

/**
 * The channels of a query of a tree, by task: its walk and the account of its answer.
 *
 * @param classifier - Whether the tree gives class probabilities.
 * @returns The declarations.
 * @example
 * ```ts
 * import { treePredictChannels } from 'omai-engine/trees'
 * Object.keys(treePredictChannels(true)) // => ['query/path', 'query/leaf', 'query/contributions', 'query/baseline']
 * ```
 */
export function treePredictChannels(classifier: boolean): ChannelTable<TreePredictChannels> {
  return {
    ...TREE_PREDICT,
    ...(classifier
      ? treeAccountChannels('the probability of each class', 'classes')
      : treeAccountChannels('the prediction')),
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The classic multiway trees.

const real = stepChannels.real
const count = stepChannels.integer

/** The node just decided by a classic tree: a leaf, or the feature it splits and how good the split is. */
export type ClassicSplit =
  | {
      readonly node: number
      readonly depth: number
      readonly samples: number
      readonly impurity: number
      readonly leaf: true
    }
  | {
      readonly node: number
      readonly depth: number
      readonly samples: number
      readonly impurity: number
      readonly leaf: false
      readonly feature: number
      readonly branches: number
      readonly gain: number
      /** CHAID's adjusted p-value (the other growers leave it at 1). */
      readonly pValue: number
    }

/** The category groups CHAID formed at a node: group `g` is `categories[offsets[g]]` up to `offsets[g + 1]`. */
export interface ClassicMerge {
  readonly node: number
  readonly feature: number
  /** Where each group starts, and the total `[groups + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The category codes of the groups, one after another `[categories]`. */
  readonly categories: Tensor<'float64'>
  readonly pValue: number
}

/** What the fit of a classic tree can report. */
export interface ClassicFitChannels {
  readonly 'tree/split': Stepped<readonly ClassicSplit[]>
  readonly 'tree/leaves': CountSteps
  readonly 'tree/merge': Stepped<readonly ClassicMerge[]>
}

/** The fit channels of `classicTreeClassifier`. */
export const CLASSIC_FIT: ChannelTable<ClassicFitChannels> = {
  'tree/split': stepChannel(
    'the node just decided: its feature, how many branches, the gain',
    valueTypes.either(
      'leaf',
      valueTypes.record(COMMON),
      valueTypes.record({
        ...COMMON,
        feature: valueTypes.integer('feature index'),
        branches: valueTypes.integer('number of branches'),
        gain: valueTypes.real('gain of the split'),
        pValue: valueTypes.real('adjusted p-value'),
      }),
    ),
  ),
  'tree/leaves': count('leaves so far'),
  'tree/merge': onlyWhen(
    'mode chaid',
    stepChannel(
      'the category groups CHAID formed at the node and the adjusted p-value',
      valueTypes.record({
        node: valueTypes.integer('node id'),
        feature: valueTypes.integer('feature index'),
        offsets: valueTypes.int32(['groups + 1'], 'where each group starts'),
        categories: valueTypes.float64(['categories'], 'category codes, group by group'),
        pValue: valueTypes.real('adjusted p-value'),
      }),
    ),
  ),
}

/** The nodes of a multiway or hyperplane tree each query passed, one row after another. */
export interface NodeTests {
  /** Where each query's tests start, and the total `[queries + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The node of each test `[tests]`. */
  readonly node: Tensor<'int32'>
}

/** The tests of a classic tree: the feature read, the query's value and the child it went to. */
export interface ClassicPathTests extends NodeTests {
  readonly feature: Tensor<'int32'>
  /** The query's value of the feature `[tests]`. */
  readonly value: Tensor<'float64'>
  /** The node the query went to `[tests]`. */
  readonly child: Tensor<'int32'>
}

/** What a query of a classic tree can report. */
export interface ClassicPredictChannels {
  /** The tests passed; a query stops early at a missing value or a category no branch holds. */
  readonly 'query/path': ClassicPathTests
  /** The node each query stops at `[queries]`. */
  readonly 'query/leaf': Tensor<'int32'>
}

const OFFSETS = valueTypes.int32(['queries + 1'], 'where the tests of each query start')
const LEAVES = valueTypes.int32(['queries'])

/** The predict channels of `classicTreeClassifier`. */
export const CLASSIC_PREDICT: ChannelTable<ClassicPredictChannels> = {
  'query/path': onceChannel(
    'the tests each query passed, root first',
    valueTypes.record({
      offsets: OFFSETS,
      node: valueTypes.int32(['tests'], 'node of each test'),
      feature: valueTypes.int32(['tests'], 'feature tested'),
      value: valueTypes.float64(['tests'], 'the value of the query'),
      child: valueTypes.int32(['tests'], 'the node the query went to'),
    }),
  ),
  'query/leaf': onceChannel('the node each query stops at', LEAVES),
}

// ---------------------------------------------------------------------------------------------------------------------
// The Hoeffding tree.

/** A leaf the Hoeffding tree split: the test, its merit, the runner-up and the bound that separated them. */
export interface HoeffdingSplit {
  readonly node: number
  readonly depth: number
  readonly samples: number
  readonly feature: number
  readonly threshold: number
  readonly merit: number
  readonly runnerUp: number
  readonly bound: number
}

/** What the fit of a Hoeffding tree can report. */
export interface HoeffdingFitChannels {
  readonly 'tree/split': Stepped<readonly HoeffdingSplit[]>
  readonly 'tree/leaves': CountSteps
  readonly 'tree/depth': CountSteps
  readonly 'eval/accuracy': RealSteps
}

/** The fit channels of `hoeffdingTreeClassifier`. */
export const HOEFFDING_FIT: ChannelTable<HoeffdingFitChannels> = {
  'tree/split': stepChannel(
    'a leaf split: its feature and threshold, the merit, the runner-up and the bound',
    valueTypes.record({
      node: valueTypes.integer('node id'),
      depth: valueTypes.integer('depth of the node'),
      // Not whole: a split hands each child its share of the Gaussian summaries.
      samples: valueTypes.real('examples at the leaf, shared out by earlier splits'),
      feature: valueTypes.integer('feature index'),
      threshold: valueTypes.real('cut'),
      merit: valueTypes.real('merit of the best split'),
      runnerUp: valueTypes.real('merit of the second best'),
      bound: valueTypes.real('Hoeffding bound'),
    }),
  ),
  'tree/leaves': count('leaves so far'),
  'tree/depth': count('depth of the deepest node'),
  'eval/accuracy': real('prequential accuracy: each example classified before it is learnt', 'higher'),
}

// ---------------------------------------------------------------------------------------------------------------------
// The oblique tree.

/** What {@link obliqueGrowAlgorithm} writes. */
export interface ObliqueGrowChannels {
  readonly leaves: CountSteps
  readonly depth: CountSteps
  readonly impurity: RealSteps
  readonly decrease: RealSteps
}

/**
 * The channels of {@link obliqueGrowAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { obliqueGrowChannels } from 'omai-engine/trees'
 * Object.keys(obliqueGrowChannels) // => ['leaves', 'depth', 'impurity', 'decrease']
 * ```
 */
export const obliqueGrowChannels: ChannelTable<ObliqueGrowChannels> = {
  leaves: stepChannels.integer('leaves so far, counting the nodes not yet decided'),
  depth: stepChannels.integer('the depth of the deepest node so far'),
  impurity: stepChannels.real('the weighted impurity of the leaves so far', 'lower'),
  decrease: stepChannels.real('the weighted impurity decrease of the node just split', 'higher'),
}

/** What the fit of an oblique tree can report: its grower's channels. */
export interface ObliqueFitChannels extends PrefixedChannels<'solver', ObliqueGrowChannels> {}

/** The fit channels of the oblique trees. */
export const OBLIQUE_FIT: ChannelTable<ObliqueFitChannels> = prefixChannels('solver', obliqueGrowChannels)

/** The tests of an oblique tree: the signed distance to the node's hyperplane and the side taken. */
export interface ObliquePathTests extends NodeTests {
  /** `w.x - threshold` of the query at the node `[tests]`. */
  readonly margin: Tensor<'float64'>
  readonly goesLeft: Tensor<'bool'>
}

/** What a query of an oblique tree can report. */
export interface ObliquePredictChannels {
  readonly 'query/path': ObliquePathTests
  readonly 'query/leaf': Tensor<'int32'>
}

/** The predict channels of the oblique trees. */
export const OBLIQUE_PREDICT: ChannelTable<ObliquePredictChannels> = {
  'query/path': onceChannel(
    'the hyperplane tests each query passed, root first',
    valueTypes.record({
      offsets: OFFSETS,
      node: valueTypes.int32(['tests'], 'node of each test'),
      margin: valueTypes.float64(['tests'], 'signed distance to the hyperplane'),
      goesLeft: valueTypes.bool(['tests'], 'the side taken'),
    }),
  ),
  'query/leaf': onceChannel('the leaf each query reaches', LEAVES),
}

// ---------------------------------------------------------------------------------------------------------------------
// The soft tree.

/** The tensors a soft tree's fit writes at each iterate, beside its solver's metrics. */
export interface SoftTreeIterateChannels {
  readonly gates: TensorSteps
  readonly leaves: TensorSteps
}

/**
 * The gates and leaves of each iterate of a soft tree's fit.
 *
 * @example
 * ```ts
 * import { softTreeIterateChannels } from 'omai-engine/trees'
 * Object.keys(softTreeIterateChannels) // => ['gates', 'leaves']
 * ```
 */
export const softTreeIterateChannels: ChannelTable<SoftTreeIterateChannels> = {
  gates: withRole(
    'param',
    stepChannels.float64('each gate: its unit direction then its threshold', 'gates', 'parameters'),
  ),
  leaves: withRole('param', stepChannels.float64('the value of each leaf', 'leaves', 'outputs')),
}

/** What the fit of a soft tree can report: the solver's channels, and the gates and leaves of each iterate. */
export interface SoftTreeFitChannels extends SolverChannels, PrefixedChannels<'solver', SoftTreeIterateChannels> {}

/** The fit channels of the soft trees. */
export const SOFT_TREE_FIT: ChannelTable<SoftTreeFitChannels> = {
  ...solverChannels,
  ...prefixChannels('solver', softTreeIterateChannels),
}

/** What a query of a soft tree can report. */
export interface SoftTreePredictChannels {
  /** The probability of going right at every gate `[queries, gates]`, what `gates` returns. */
  readonly 'query/gates': Tensor<'float64'>
  /** The probability of reaching every leaf `[queries, leaves]`, what `reach` returns. */
  readonly 'query/reach': Tensor<'float64'>
}

/** The predict channels of the soft trees. */
export const SOFT_TREE_PREDICT: ChannelTable<SoftTreePredictChannels> = {
  'query/gates': onceChannel('the value of every gate', valueTypes.float64(['queries', 'gates'])),
  'query/reach': onceChannel('the probability of reaching every leaf', valueTypes.float64(['queries', 'leaves'])),
}
