/**
 * What the CART trees can report: while growing, each node's decision and candidates, the size, impurity and training
 * score of the tree so far, and the whole split search; for a query, the tests each row passed and the leaf it reached.
 * The interfaces give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The channels of the decision trees.
 */

import type { Tensor } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, type Stepped, stepChannel, valueTypes } from '../trace/index.ts'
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

/** What a query of a tree can report. */
export interface TreePredictChannels {
  readonly 'query/path': TreePathTests
  /** The leaf each query reaches `[queries]`. */
  readonly 'query/leaf': Tensor<'int32'>
}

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

/** The channels of a query of a tree. */
export const TREE_PREDICT: ChannelTable<TreePredictChannels> = {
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
