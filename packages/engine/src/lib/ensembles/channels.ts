/**
 * What the ensembles can report. A fit reports the ensemble as it grows: each member's scores, weights and samples, the
 * loss of each boosting stage, the bases of a stack. A query reports what lies behind the answer: what every member
 * said, the leaf each row reached, the raw score and its value after each stage. The interfaces give the type each
 * channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The channels of the ensembles.
 */

import type { RegressorAnswers } from '../estimator/bases/observable.ts'
import type { TreeRecord } from '../exposition/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { TREE_RECORD_TYPE, type TreeAccountChannels, treeAccountChannels } from '../trees/channels.ts'

const LEFT_OUT = 'members are fitted on samples that leave rows out'

/** The answers of an ensemble of either task: a classifier's have `proba` as well. */
export interface EnsembleAnswers extends RegressorAnswers {
  /** The probability of every class for each query `[queries, classes]`. */
  readonly proba?: Tensor
}

/** The fit channels of the averaging ensembles (bagging and the forests share them). */
export interface AveragingFitChannels {
  readonly 'ensemble/member': CountSteps
  readonly 'ensemble/weight': RealSteps
  readonly 'ensemble/trainScore': RealSteps
  readonly 'ensemble/oobScore': RealSteps
  readonly 'ensemble/oobError': RealSteps
  readonly 'ensemble/memberError': RealSteps
  /** How often each row is in the new member's sample `[n]`. */
  readonly 'ensemble/bootstrap': TensorSteps
}

/** The tree a step of an averaging ensemble added, when its members are trees. */
export interface MemberTreeChannels {
  /** The tree the step added, as a tree record. */
  readonly 'ensemble/tree': Stepped<readonly TreeRecord[]>
}

/**
 * The declaration of the tree a step added, for an averaging ensemble of trees (the forests, bagging over trees). It is
 * large, about a kilobyte a tree, so the estimators declare it on request only.
 *
 * @example
 * ```ts
 * import { MEMBER_TREE } from 'omai-engine/ensembles'
 * MEMBER_TREE['ensemble/tree'].written // => 'perStep'
 * ```
 */
export const MEMBER_TREE: ChannelTable<MemberTreeChannels> = {
  'ensemble/tree': stepChannel('the tree the step added', TREE_RECORD_TYPE),
}

/** The fit channels of bagging: those of the averaging ensembles and, when its members are trees, each tree. */
export interface BaggingFitChannels extends AveragingFitChannels, MemberTreeChannels {}

/** The fit channels of bagging, by task. */
export function baggingChannels(classifier: boolean): ChannelTable<BaggingFitChannels> {
  return {
    ...averagingChannels(classifier),
    'ensemble/tree': onlyWhen('the members are trees', MEMBER_TREE['ensemble/tree']),
  }
}

/** The fit channels of an averaging ensemble, by task. */
export function averagingChannels(classifier: boolean): ChannelTable<AveragingFitChannels> {
  const score = classifier ? 'accuracy' : 'R²'
  const error = classifier ? 'error rate' : 'mean squared error'
  return {
    'ensemble/member': stepChannels.integer('members in the ensemble so far'),
    'ensemble/weight': stepChannels.real('the new member’s weight in the average'),
    'ensemble/trainScore': stepChannels.real(`training ${score} of the average so far`, 'higher'),
    'ensemble/oobScore': onlyWhen(LEFT_OUT, stepChannels.real(`out-of-bag ${score} of the average so far`, 'higher')),
    'ensemble/oobError': onlyWhen(LEFT_OUT, stepChannels.real(`out-of-bag ${error} of the average so far`, 'lower')),
    'ensemble/memberError': onlyWhen(
      LEFT_OUT,
      stepChannels.real(`the new member’s ${error} on the rows it did not see`, 'lower'),
    ),
    'ensemble/bootstrap': stepChannel('how often each row is in the new member’s sample', valueTypes.float64(['n'])),
  }
}

/** The fit channels of the forests: those of the averaging ensembles, each tree and the importances so far. */
export interface ForestFitChannels extends AveragingFitChannels, MemberTreeChannels {
  /** The impurity importance of each feature, averaged over the trees so far `[features]`. */
  readonly 'ensemble/importances': TensorSteps
}

/** The fit channels of a forest, by task. */
export function forestChannels(classifier: boolean): ChannelTable<ForestFitChannels> {
  return {
    ...averagingChannels(classifier),
    ...MEMBER_TREE,
    'ensemble/importances': stepChannel(
      'the impurity importance of each feature, averaged over the trees so far',
      valueTypes.float64(['features']),
    ),
  }
}

/** What each member of an ensemble said of each query. */
export interface MemberChannels {
  /** Class probabilities `[queries, members, classes]`, or values `[queries, members]` for a regressor. */
  readonly 'query/members': Tensor<'float64'>
}

const members = (classifier: boolean): ChannelTable<MemberChannels> => ({
  'query/members': classifier
    ? onceChannel(
        'each member’s class probabilities (votes for a member without them)',
        valueTypes.float64(['queries', 'members', 'classes']),
      )
    : onceChannel('each member’s prediction', valueTypes.float64(['queries', 'members'])),
})

/** The leaf each query reached in each member. */
export interface LeavesChannels {
  /** Node id of the leaf `[queries, members]`. */
  readonly 'query/leaves': Tensor<'int32'>
}

const leaves: ChannelTable<LeavesChannels> = {
  'query/leaves': onceChannel('the leaf each query reaches in each tree', valueTypes.int32(['queries', 'members'])),
}

/** The predict channels of bagging, by task. */
export function baggingPredictChannels(classifier: boolean): ChannelTable<MemberChannels> {
  return members(classifier)
}

/** The predict channels of a forest. */
export interface ForestPredictChannels extends MemberChannels, LeavesChannels, TreeAccountChannels {}

/** The predict channels of a forest, by task. */
export function forestPredictChannels(classifier: boolean): ChannelTable<ForestPredictChannels> {
  const account = classifier
    ? treeAccountChannels('the probability of each class', 'classes')
    : treeAccountChannels('the prediction')
  return { ...members(classifier), ...leaves, ...account }
}

/** The fit channels of the random trees embedding. */
export interface EmbeddingFitChannels {
  readonly 'ensemble/member': CountSteps
  readonly 'ensemble/leaves': CountSteps
}

/** The fit channels of the random trees embedding. */
export const EMBEDDING_FIT: ChannelTable<EmbeddingFitChannels> = {
  'ensemble/member': stepChannels.integer('trees so far'),
  'ensemble/leaves': stepChannels.integer('leaves in all the trees so far (the embedding’s width)'),
}

/** The predict channels of the random trees embedding. */
export const EMBEDDING_PREDICT: ChannelTable<LeavesChannels> = leaves

/** Why AdaBoost ended before its rounds were done. */
export interface AdaBoostStop {
  /** Members kept when it stopped. */
  readonly round: number
  readonly reason: string
  /** The weighted error that ended it. */
  readonly error: number
}

/** The fit channels of AdaBoost. */
export interface AdaBoostFitChannels {
  readonly 'boost/error': RealSteps
  readonly 'boost/alpha': RealSteps
  readonly 'boost/trainingError': RealSteps
  readonly 'boost/stumps': CountSteps
  readonly 'ensemble/trainScore': RealSteps
  /** The row weights the member was fitted to `[n]`. */
  readonly 'ensemble/target': TensorSteps
  readonly 'boost/stopped': Stepped<readonly AdaBoostStop[]>
}

/** The fit channels of AdaBoost. */
export const ADABOOST_FIT: ChannelTable<AdaBoostFitChannels> = {
  'boost/error': stepChannels.real('the weighted error of the member just added', 'lower'),
  'boost/alpha': stepChannels.real('the member’s weight in the vote'),
  'boost/trainingError': stepChannels.real('the ensemble’s training error (1 - accuracy, or 1 - R²)', 'lower'),
  'boost/stumps': stepChannels.integer('members so far'),
  'ensemble/trainScore': stepChannels.real('the ensemble’s training accuracy (or R²)', 'higher'),
  'ensemble/target': stepChannel('the row weights the member was fitted to', valueTypes.float64(['n'])),
  'boost/stopped': onlyWhen(
    'boosting ends early',
    stepChannel(
      'boosting ended early: a perfect member, or one no better than chance',
      valueTypes.record({ round: valueTypes.integer(), reason: valueTypes.text(), error: valueTypes.real() }),
    ),
  ),
}

/** The predict channels of AdaBoost. */
export interface AdaBoostPredictChannels extends MemberChannels {
  /** The classifier's decision for each class `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of the AdaBoost classifier. */
export const ADABOOST_CLASSIFIER_PREDICT: ChannelTable<AdaBoostPredictChannels> = {
  'query/members': onceChannel(
    'what each member gave: its class probabilities (SAMME.R) or its vote (SAMME)',
    valueTypes.float64(['queries', 'members', 'classes']),
  ),
  'query/score': onceChannel('the weighted decision for each class', valueTypes.float64(['queries', 'classes'])),
}

/** The predict channels of AdaBoost.R2: the predictions the weighted median is taken over. */
export const ADABOOST_REGRESSOR_PREDICT: ChannelTable<MemberChannels> = members(false)

/** Why gradient boosting stopped before its stages were done. */
export interface BoostingStop {
  readonly round: number
  readonly validLoss: number
  readonly bestValid: number
}

/** The fit channels of gradient boosting. */
export interface BoostingFitChannels {
  readonly 'boost/round': CountSteps
  readonly 'ensemble/weight': RealSteps
  readonly 'boost/trainLoss': RealSteps
  readonly 'boost/validLoss': RealSteps
  readonly 'eval/loss': RealSteps
  /** The negative gradient the stage's tree was fitted to `[n]`. */
  readonly 'boost/residuals': TensorSteps
  readonly 'boost/bins': CountSteps
  /** The leaf values of the stage's tree `[leaves]`. */
  readonly 'boost/leafValues': TensorSteps
  readonly 'boost/stopped': Stepped<readonly BoostingStop[]>
  /** The feature each split of the stage's trees tests `[splits]`. */
  readonly 'boost/splitFeatures': Stepped<readonly Tensor<'int32'>[]>
  /** The stage's splits by categories. */
  readonly 'boost/categorySplits': Stepped<readonly CategorySplits[]>
  /** The cuts monotonic constraints refused while the stage's trees were grown. */
  readonly 'boost/refused': CountSteps
  /** The leaves of the stage whose value monotonic constraints moved. */
  readonly 'boost/clipped': CountSteps
  /** The trees the stage added, one per output (one per class of a multiclass classifier), as tree records. */
  readonly 'boost/trees': Stepped<readonly (readonly TreeRecord[])[]>
}

/** The splits of a stage that are by categories: split `s` sends left the codes from `offsets[s]` to `offsets[s + 1]`. */
export interface CategorySplits {
  /** The feature of each split `[splits]`. */
  readonly feature: Tensor<'int32'>
  /** Where each split's codes start, and the total `[splits + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The codes sent left, split after split `[codes]`. */
  readonly codes: Tensor<'float64'>
}

/** The fit channels of gradient boosting, exact trees and histograms alike. */
export const BOOSTING_FIT: ChannelTable<BoostingFitChannels> = {
  'boost/round': stepChannels.integer('stages so far'),
  'ensemble/weight': stepChannels.real('the learning rate each stage is added with'),
  'boost/trainLoss': stepChannels.real('the loss on the rows the stage was fitted to', 'lower'),
  'boost/validLoss': onlyWhen(
    'rows are held out, or left out of the subsample',
    stepChannels.real('the loss on held-out rows (or out of bag, when subsampling)', 'lower'),
  ),
  'eval/loss': stepChannels.real('the held-out loss when there is one, the training loss otherwise', 'lower'),
  'boost/residuals': stepChannel('the negative gradient the stage’s tree was fitted to', valueTypes.float64(['n'])),
  'boost/bins': onlyWhen('histogram boosting', stepChannels.integer('bins per feature')),
  'boost/leafValues': stepChannel('the leaf values of the stage’s tree', valueTypes.float64(['leaves'])),
  'boost/stopped': onlyWhen(
    'early stopping',
    stepChannel(
      'early stopping: the held-out loss stopped improving',
      valueTypes.record({ round: valueTypes.integer(), validLoss: valueTypes.real(), bestValid: valueTypes.real() }),
    ),
  ),
  'boost/splitFeatures': stepChannel('the feature each split of the stage’s trees tests', valueTypes.int32(['splits'])),
  'boost/categorySplits': onlyWhen(
    'categorical features',
    stepChannel(
      'the stage’s splits by categories: the feature and the codes sent left',
      valueTypes.record({
        feature: valueTypes.int32(['splits']),
        offsets: valueTypes.int32(['splits + 1']),
        codes: valueTypes.float64(['codes']),
      }),
    ),
  ),
  'boost/refused': onlyWhen(
    'monotonic constraints',
    stepChannels.integer('cuts the monotonic constraints refused while the stage’s trees were grown'),
  ),
  'boost/clipped': onlyWhen(
    'monotonic constraints',
    stepChannels.integer('leaves of the stage whose value the monotonic constraints moved'),
  ),
  'boost/trees': stepChannel(
    'the trees the stage added, one per output, fitted to the negative gradient',
    valueTypes.list(TREE_RECORD_TYPE),
  ),
}

/** The predict channels of gradient boosting. */
export interface BoostingPredictChannels extends TreeAccountChannels {
  /** The raw prediction `[queries, outputs]`: one output, or one per class beyond two. */
  readonly 'query/score': Tensor<'float64'>
  /** The raw prediction after each stage `[queries, stages, outputs]`. */
  readonly 'query/stages': Tensor<'float64'>
}

/** The predict channels of gradient boosting. */
export const BOOSTING_PREDICT: ChannelTable<BoostingPredictChannels> = {
  ...treeAccountChannels('the raw prediction', 'outputs'),
  'query/score': onceChannel('the raw prediction of each query', valueTypes.float64(['queries', 'outputs'])),
  'query/stages': onceChannel(
    'the raw prediction after each stage',
    valueTypes.float64(['queries', 'stages', 'outputs']),
  ),
}

/** The fit channels of NGBoost. */
export interface NgboostFitChannels {
  readonly 'boost/round': CountSteps
  readonly 'boost/trainLoss': RealSteps
  readonly 'boost/scaling': RealSteps
}

/** The fit channels of NGBoost. */
export const NGBOOST_FIT: ChannelTable<NgboostFitChannels> = {
  'boost/round': stepChannels.integer('rounds so far'),
  'boost/trainLoss': stepChannels.real('the mean score on the training rows', 'lower'),
  'boost/scaling': stepChannels.real('the scale the round’s line search chose (0: no step lowered the loss)'),
}

/** The predict channels of NGBoost. */
export interface NgboostPredictChannels {
  /** The internal parameters of each query's distribution `[queries, parameters]`. */
  readonly 'query/parameters': Tensor<'float64'>
  /** The parameters after each round `[queries, stages, parameters]`. */
  readonly 'query/stages': Tensor<'float64'>
}

/** The predict channels of NGBoost. */
export const NGBOOST_PREDICT: ChannelTable<NgboostPredictChannels> = {
  'query/parameters': onceChannel(
    'the parameters of each query’s distribution (location and log scale, or the log rate)',
    valueTypes.float64(['queries', 'parameters']),
  ),
  'query/stages': onceChannel(
    'the parameters after each round',
    valueTypes.float64(['queries', 'stages', 'parameters']),
  ),
}

/** The fit channels of explainable boosting. */
export interface EbmFitChannels {
  readonly 'boost/round': CountSteps
  readonly 'boost/trainLoss': RealSteps
  readonly 'boost/feature': CountSteps
  /** The mean absolute move of each feature's shape function in the cycle `[features]`. */
  readonly 'boost/shapeChange': TensorSteps
}

/** The fit channels of explainable boosting. */
export const EBM_FIT: ChannelTable<EbmFitChannels> = {
  'boost/round': stepChannels.integer('cycles over the features (then the pairs) so far'),
  'boost/trainLoss': stepChannels.real('the training loss (squared error or log loss)', 'lower'),
  'boost/feature': stepChannels.integer('the feature whose shape function moved most in the cycle (main effects only)'),
  'boost/shapeChange': stepChannel(
    'the mean absolute move of each feature’s shape function in the cycle (main effects only)',
    valueTypes.float64(['features']),
  ),
}

/** The predict channels of explainable boosting. */
export interface EbmPredictChannels {
  /** What each term adds to each query's score `[queries, terms]`. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The intercept and the contributions, summed `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of explainable boosting. */
export const EBM_PREDICT: ChannelTable<EbmPredictChannels> = {
  'query/contributions': onceChannel(
    'what each term adds to each query’s score',
    valueTypes.float64(['queries', 'terms']),
  ),
  'query/score': onceChannel('the intercept and the contributions, summed', valueTypes.float64(['queries'])),
}

/** The fit channels of voting and stacking. */
export interface StackingFitChannels {
  readonly 'ensemble/baseScores': TensorSteps
  readonly 'ensemble/weights': TensorSteps
  readonly 'ensemble/diversity': TensorSteps
  readonly 'ensemble/weight': RealSteps
  readonly 'ensemble/trainScore': RealSteps
  /** A stack's matrix Z of out-of-fold predictions, on its last step `[rows, columns]`. */
  readonly 'ensemble/outOfFold': TensorSteps
  readonly 'eval/accuracy': RealSteps
  readonly 'eval/r2': RealSteps
}

/** The fit channels of voting and stacking. */
export const STACKING_FIT: ChannelTable<StackingFitChannels> = {
  'ensemble/baseScores': stepChannel('each base estimator’s training score', valueTypes.float64(['bases'])),
  'ensemble/weights': stepChannel(
    'the vote weights, or what the meta-learner gave each base',
    valueTypes.float64(['weights']),
  ),
  'ensemble/diversity': stepChannel(
    'how often each pair of bases disagree on the training rows',
    valueTypes.float64(['bases', 'bases']),
  ),
  'ensemble/weight': stepChannels.real('the new base’s voting weight'),
  'ensemble/trainScore': stepChannels.real('the ensemble’s training accuracy (or R²)', 'higher'),
  'ensemble/outOfFold': onlyWhen(
    'stacking',
    stepChannel(
      'the out-of-fold predictions the final estimator is fitted to',
      valueTypes.float64(['rows', 'columns']),
    ),
  ),
  'eval/accuracy': onlyWhen('classification', stepChannels.real('the ensemble’s training accuracy so far', 'higher')),
  'eval/r2': onlyWhen('regression', stepChannels.real('the ensemble’s training R² so far', 'higher')),
}

/** The predict channels of voting and stacking. */
export interface StackingPredictChannels {
  /** The bases' outputs side by side, as a final estimator reads them `[queries, columns]`. */
  readonly 'query/meta': Tensor<'float64'>
  /** Each base's own prediction `[queries, bases]`. */
  readonly 'query/predictions': Tensor<'float64'>
}

/** The predict channels of voting and stacking. */
export const STACKING_PREDICT: ChannelTable<StackingPredictChannels> = {
  'query/meta': onceChannel(
    'the bases’ outputs side by side (and the features, under passthrough)',
    valueTypes.float64(['queries', 'columns']),
  ),
  'query/predictions': onceChannel('each base’s own prediction', valueTypes.float64(['queries', 'bases'])),
}

/** The fit channels of TrAdaBoost. */
export interface TrAdaBoostFitChannels {
  readonly 'transfer/targetError': RealSteps
  readonly 'transfer/beta': RealSteps
  readonly 'transfer/sourceShare': RealSteps
  /** The row weights the member was fitted to `[n]`. */
  readonly 'transfer/weights': TensorSteps
}

/** The fit channels of TrAdaBoost. */
export const TRADABOOST_FIT: ChannelTable<TrAdaBoostFitChannels> = {
  'transfer/targetError': stepChannels.real(
    'the weighted error of the member just fitted, on the target rows only',
    'lower',
  ),
  'transfer/beta': stepChannels.real('the factor error / (1 - error) of the round'),
  'transfer/sourceShare': stepChannels.real('the share of the weight on the source rows in the round'),
  'transfer/weights': stepChannel(
    'the row weights the member was fitted to (summing to one)',
    valueTypes.float64(['n']),
  ),
}

/** The predict channels of TrAdaBoost. */
export interface TrAdaBoostPredictChannels {
  /** The label each member gave `[queries, members]`. */
  readonly 'query/members': Tensor<'float64'>
  /** The weighted votes of the second half of the members `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of TrAdaBoost. */
export const TRADABOOST_PREDICT: ChannelTable<TrAdaBoostPredictChannels> = {
  'query/members': onceChannel('the label each member gave', valueTypes.float64(['queries', 'members'])),
  'query/score': onceChannel(
    'the weighted votes of the second half of the members, per class',
    valueTypes.float64(['queries', 'classes']),
  ),
}

/** The predict channels of the quantile regression forest. */
export interface QuantileForestPredictChannels {
  /** The weight of each training row at each query `[queries, rows]`. */
  readonly 'query/weights': Tensor<'float64'>
}

/** The predict channels of the quantile regression forest. */
export const QUANTILE_FOREST_PREDICT: ChannelTable<QuantileForestPredictChannels> = {
  'query/weights': onceChannel(
    'the weight of each training row at each query, which the mean and the quantiles are read from',
    valueTypes.float64(['queries', 'rows']),
  ),
}
