/**
 * What the estimators of `learn` can report: while fitting, the elimination and search of the feature-selection
 * wrappers and the steps of a pipeline; for a query, what lies behind the answer. The interfaces give the type each channel is read as, and the
 * tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the learning estimators.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const { integer, real, int32 } = stepChannels

/** What every recursive elimination reports. */
export interface EliminationChannels {
  /** The features still in. */
  readonly 'solver/nFeatures': CountSteps
}

/** What a fit of `rfe` can report, one value per round of elimination. */
export interface RfeFitChannels extends EliminationChannels {
  readonly 'rfe/remaining': CountSteps
  readonly 'rfe/dropped': CountSteps
  readonly 'rfe/ranking': TensorSteps<'int32'>
}

/** The fit channels of `rfe`. */
export const RFE_FIT: ChannelTable<RfeFitChannels> = {
  'solver/nFeatures': integer('features remaining'),
  'rfe/remaining': integer('features still in after the round'),
  'rfe/dropped': integer('features dropped in the round'),
  'rfe/ranking': int32('1 for kept features, else the rounds survived plus one', 'features'),
}

/** What a fit of `rfecv` can report: one value per fold, then those of the count it chooses. */
export interface RfecvFitChannels extends EliminationChannels {
  readonly 'rfecv/fold': CountSteps
  readonly 'rfecv/best': CountSteps
  readonly 'rfecv/remaining': CountSteps
}

/** The fit channels of `rfecv`. */
export const RFECV_FIT: ChannelTable<RfecvFitChannels> = {
  'solver/nFeatures': integer('the feature count chosen'),
  'rfecv/fold': integer('the fold whose elimination path was just scored (from 0)'),
  'rfecv/best': integer('the feature count with the best total score, once all folds are done'),
  'rfecv/remaining': integer('features kept by the final elimination'),
}

/** What a fit of `sequentialFeatureSelector` can report, one value per feature added or removed. */
export interface SequentialFitChannels {
  readonly score: RealSteps
}

/** The fit channels of `sequentialFeatureSelector`. */
export const SEQUENTIAL_FIT: ChannelTable<SequentialFitChannels> = {
  score: real('the best mean CV score of the step', 'higher'),
}

/** What lies behind the answer of a wrapper that selects features for a model. */
export interface SelectedPredictChannels {
  /** The columns of each query that the final model is asked about, `values` `[queries, kept]`. */
  readonly 'query/selected': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `rfe` and `rfecv`. */
export const SELECTED_PREDICT: ChannelTable<SelectedPredictChannels> = {
  'query/selected': onceChannel(
    'the columns of each query that the final model is asked about',
    valueTypes.record({ values: valueTypes.float64(['queries', 'kept']) }),
  ),
}

/** What a fit of `pipeline` can report, one value per step fitted. */
export interface PipelineFitChannels {
  readonly step: CountSteps
  /** The training rows as the steps so far leave them, `values` `[rows, columns]`. */
  readonly output: Stepped<readonly { readonly values: Tensor<'float64'> }[]>
}

/** The fit channels of `pipeline`. */
export const PIPELINE_FIT: ChannelTable<PipelineFitChannels> = {
  step: integer('the index of the step just fitted'),
  output: stepChannel(
    'the output of the step just fitted (training data)',
    valueTypes.record({ values: valueTypes.float64(['rows', 'columns']) }),
  ),
}

/** What the steps of a pipeline make of each query. */
export interface PipelinePredictChannels {
  /**
   * The output of every step that transforms, side by side: `values` `[queries, cells]`, where step `i` of them holds
   * the columns from `offsets[i]` to `offsets[i + 1]`.
   */
  readonly 'query/outputs': { readonly values: Tensor<'float64'>; readonly offsets: Tensor<'int32'> }
}

/** The predict channels of `pipeline`. */
export const PIPELINE_PREDICT: ChannelTable<PipelinePredictChannels> = {
  'query/outputs': onceChannel(
    'the output of every step that transforms, side by side, with where each starts',
    valueTypes.record({
      values: valueTypes.float64(['queries', 'cells']),
      offsets: valueTypes.int32(['outputs+1']),
    }),
  ),
}

/** What lies behind the answer of `transformedTargetRegressor`. */
export interface TargetPredictChannels {
  /** The regressor's prediction on the transformed scale, before the inverse `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `transformedTargetRegressor`. */
export const TARGET_PREDICT: ChannelTable<TargetPredictChannels> = {
  'query/score': onceChannel("the regressor's prediction on the transformed scale", valueTypes.float64(['queries'])),
}

/** What lies behind the answer of `calibratedClassifierCV`. */
export interface CalibratedPredictChannels {
  /**
   * What each member's classifier says before calibration, `values` `[members, queries, scores]`: its decision
   * values, or its probabilities. NaN marks a class a member never saw.
   */
  readonly 'query/score': { readonly values: Tensor<'float64'> }
  /** Each member's calibrated probabilities `[members, queries, classes]`; the answer is their mean. */
  readonly 'query/members': Tensor<'float64'>
}

/** The predict channels of `calibratedClassifierCV`. */
export const CALIBRATED_PREDICT: ChannelTable<CalibratedPredictChannels> = {
  'query/score': onceChannel(
    "each member's decision values or probabilities before calibration",
    valueTypes.record({ values: valueTypes.float64(['members', 'queries', 'scores']) }),
  ),
  'query/members': onceChannel(
    "each member's calibrated probabilities",
    valueTypes.float64(['members', 'queries', 'classes']),
  ),
}

/** What lies behind the answer of a thresholded classifier. */
export interface ThresholdPredictChannels {
  /** The positive class's score of each query, which the threshold is compared with `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `fixedThresholdClassifier` and `tunedThresholdClassifierCV`. */
export const THRESHOLD_PREDICT: ChannelTable<ThresholdPredictChannels> = {
  'query/score': onceChannel("the positive class's score of each query", valueTypes.float64(['queries'])),
}

/** What a fit of a reduction to binary problems can report, one value per problem solved. */
export interface ProblemFitChannels {
  readonly 'solver/problems': CountSteps
}

/** The fit channels of the multiclass, multilabel and multi-output reductions. */
export const PROBLEM_FIT: ChannelTable<ProblemFitChannels> = {
  'solver/problems': integer('binary problems solved so far'),
}

/** What lies behind the answer of a reduction over binary models. */
export interface ProblemPredictChannels {
  /** What each binary model says of each query, `values` `[queries, problems]`: a decision value or a probability. */
  readonly 'query/problems': { readonly values: Tensor<'float64'> }
}

const problems = onceChannel(
  'what each binary model says of each query',
  valueTypes.record({ values: valueTypes.float64(['queries', 'problems']) }),
)

/** The predict channels of `oneVsRest` and `nestedDichotomies`. */
export const PROBLEM_PREDICT: ChannelTable<ProblemPredictChannels> = { 'query/problems': problems }

/** What lies behind the answer of `oneVsOne`. */
export interface OneVsOnePredictChannels extends ProblemPredictChannels {
  /** The votes each class got, `values` `[queries, classes]`. */
  readonly 'query/votes': { readonly values: Tensor<'float64'> }
  /** The votes with the confidences as tie-break, which the label is read from, `values` `[queries, classes]`. */
  readonly 'query/score': { readonly values: Tensor<'float64'> }
}

const perClass = (description: string) =>
  onceChannel(description, valueTypes.record({ values: valueTypes.float64(['queries', 'classes']) }))

/** The predict channels of `oneVsOne`. */
export const ONE_VS_ONE_PREDICT: ChannelTable<OneVsOnePredictChannels> = {
  'query/problems': problems,
  'query/votes': perClass('the votes each class got'),
  'query/score': perClass('the votes with the confidences as tie-break, which the label is read from'),
}

/** What lies behind the answer of `outputCode`. */
export interface OutputCodePredictChannels extends ProblemPredictChannels {
  /** The distance of the confidences from each class's code word, `values` `[queries, classes]`. */
  readonly 'query/distances': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `outputCode`. */
export const OUTPUT_CODE_PREDICT: ChannelTable<OutputCodePredictChannels> = {
  'query/problems': problems,
  'query/distances': perClass("the distance of the confidences from each class's code word"),
}

/** The predict channels of the multi-output models and chains. */
export const OUTPUTS_PREDICT: ChannelTable<ProblemPredictChannels> = {
  'query/problems': onceChannel(
    'what each model gives the next of its chain, or predicts when there is none, in the order fitted',
    valueTypes.record({ values: valueTypes.float64(['queries', 'problems']) }),
  ),
}

/** What lies behind the answer of `labelPowerset`. */
export interface PowersetPredictChannels {
  /** The combination of labels the base chose for each query, an index into `params.plan.combinations`. */
  readonly 'query/combination': Tensor<'int32'>
  /** The probability of each combination `[queries, combinations]`; null when the base gives none. */
  readonly 'query/combinations': Tensor<'float64'> | null
}

/** The predict channels of `labelPowerset`. */
export const POWERSET_PREDICT: ChannelTable<PowersetPredictChannels> = {
  'query/combination': onceChannel('the combination of labels the base chose', valueTypes.int32(['queries'])),
  'query/combinations': onceChannel(
    'the probability of each combination of labels',
    valueTypes.nullable(valueTypes.float64(['queries', 'combinations'])),
  ),
}

/** What lies behind the answer of `ensembleOfChains`. */
export interface EnsembleOfChainsPredictChannels {
  /** Each chain's label probabilities `[queries, members, labels]`; the answer's probabilities are their mean. */
  readonly 'query/members': Tensor<'float64'>
}

/** The predict channels of `ensembleOfChains`. */
export const ENSEMBLE_OF_CHAINS_PREDICT: ChannelTable<EnsembleOfChainsPredictChannels> = {
  'query/members': onceChannel(
    'the label probabilities of each chain',
    valueTypes.float64(['queries', 'members', 'labels']),
  ),
}

/** What lies behind the answer of `rakel`. */
export interface RakelPredictChannels {
  /** Each model's labels at their places among all labels `[queries, members, labels]`. */
  readonly 'query/members': Tensor<'float64'>
  /** The votes each label got `[queries, labels]`; the answer's probabilities are these over the label's coverage. */
  readonly 'query/votes': Tensor<'float64'>
}

/** The predict channels of `rakel`. */
export const RAKEL_PREDICT: ChannelTable<RakelPredictChannels> = {
  'query/members': onceChannel(
    'the labels each model gave, at their places among all labels',
    valueTypes.float64(['queries', 'members', 'labels']),
  ),
  'query/votes': onceChannel('the votes each label got', valueTypes.float64(['queries', 'labels'])),
}

/** What a fit that absorbs its training rows one at a time can report. */
export interface RowsFitChannels {
  /** The training rows absorbed after each step. */
  readonly 'solver/rows': CountSteps
}

/** The fit channels of the estimators that absorb their training rows one at a time. */
export const ROWS_FIT: ChannelTable<RowsFitChannels> = {
  'solver/rows': integer('training rows absorbed so far'),
}

/** What a fit of `naiveBayes` or `aode` can report, one value per row counted. */
export interface PrequentialFitChannels extends RowsFitChannels {
  /** The rows predicted right before they were absorbed, as a share. */
  readonly 'solver/accuracy': RealSteps
  /** The mean log loss of each row's class before it was absorbed. */
  readonly 'solver/logLoss': RealSteps
}

/** The fit channels of `naiveBayes` and `aode`. */
export const PREQUENTIAL_FIT: ChannelTable<PrequentialFitChannels> = {
  ...ROWS_FIT,
  'solver/accuracy': real('the share of rows predicted right before they were absorbed', 'higher'),
  'solver/logLoss': real("the mean log loss of each row's class before it was absorbed", 'lower'),
}

/** What a fit of `treeAugmentedNaiveBayes` can report, one value per edge added to the tree. */
export interface TreeFitChannels {
  readonly 'solver/edges': CountSteps
  readonly 'solver/weight': RealSteps
  /** The edge just added: the feature already in the tree, the one joined to it and their weight. */
  readonly 'solver/edge': Stepped<
    readonly { readonly parent: number; readonly child: number; readonly weight: number }[]
  >
}

/** The fit channels of `treeAugmentedNaiveBayes`. */
export const TREE_FIT: ChannelTable<TreeFitChannels> = {
  'solver/edges': integer('edges in the tree so far'),
  'solver/weight': real('the conditional mutual information of the edge just added'),
  'solver/edge': stepChannel(
    'the edge just added to the tree',
    valueTypes.record({ parent: valueTypes.integer(), child: valueTypes.integer(), weight: valueTypes.real() }),
  ),
}

/** The score of each class, which a classifier's answers are read from. */
export interface ClassScorePredictChannels {
  /** `values` `[queries, classes]`; -Infinity for a class that was never seen. */
  readonly 'query/score': { readonly values: Tensor<'float64'> }
}

const CLASS_SCORE = perClass('the score of each class, before the probabilities are read from it')

const perFeatureAndClass = (description: string) =>
  onceChannel(description, valueTypes.record({ values: valueTypes.float64(['queries', 'features', 'classes']) }))

/** What lies behind the answer of `discriminantAnalysis`. */
export interface DiscriminantPredictChannels extends ClassScorePredictChannels {
  /** The squared distance to each class mean under that class's covariance; null when the covariance is pooled. */
  readonly 'query/distances': Tensor<'float64'> | null
  /** What each feature adds to each linear score `[queries, features, classes]`; null without a pooled covariance. */
  readonly 'query/contributions': Tensor<'float64'> | null
}

/** The predict channels of `discriminantAnalysis`. */
export const DISCRIMINANT_PREDICT: ChannelTable<DiscriminantPredictChannels> = {
  'query/score': CLASS_SCORE,
  'query/distances': onceChannel(
    "the squared distance to each class mean under that class's own covariance",
    valueTypes.nullable(valueTypes.float64(['queries', 'classes'])),
  ),
  'query/contributions': onceChannel(
    'what each feature adds to each linear score, under a pooled covariance',
    valueTypes.nullable(valueTypes.float64(['queries', 'features', 'classes'])),
  ),
}

/** What lies behind the answer of `kernelFisherDiscriminant`. */
export interface KernelFisherPredictChannels extends ClassScorePredictChannels {
  /** The kernel of each query with each training row `[queries, support]`. */
  readonly 'query/kernel': Tensor<'float64'>
}

/** The predict channels of `kernelFisherDiscriminant`. */
export const KERNEL_FISHER_PREDICT: ChannelTable<KernelFisherPredictChannels> = {
  'query/kernel': onceChannel(
    'the kernel of each query with each training row',
    valueTypes.float64(['queries', 'support']),
  ),
  'query/score': CLASS_SCORE,
}

/** What lies behind the answer of `naiveBayes` and `treeAugmentedNaiveBayes`. */
export interface NaiveBayesPredictChannels extends ClassScorePredictChannels {
  /** The log likelihood of each feature under each class, `values` `[queries, features, classes]`. */
  readonly 'query/contributions': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `naiveBayes` and `treeAugmentedNaiveBayes`. */
export const NAIVE_BAYES_PREDICT: ChannelTable<NaiveBayesPredictChannels> = {
  'query/contributions': perFeatureAndClass('the log likelihood of each feature under each class'),
  'query/score': CLASS_SCORE,
}

/** What lies behind the answer of `aode`. */
export interface AodePredictChannels extends ClassScorePredictChannels {
  /** Which features had enough training rows to serve as the parent `[queries, features]`. */
  readonly 'query/parents': Tensor<'bool'>
  /**
   * The log joint of each class under each parent's model, `values` `[queries, features, classes]`; -Infinity for a
   * feature that does not serve as parent. The score is the log of their mean over the parents.
   */
  readonly 'query/terms': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `aode`. */
export const AODE_PREDICT: ChannelTable<AodePredictChannels> = {
  'query/parents': onceChannel(
    'which features had enough training rows to serve as the parent',
    valueTypes.bool(['queries', 'features']),
  ),
  'query/terms': perFeatureAndClass("the log joint of each class under each parent's model"),
  'query/score': CLASS_SCORE,
}

/** What lies behind the answer of `nearestCentroid`. */
export interface CentroidPredictChannels extends ClassScorePredictChannels {
  /** The distance of each query to each centroid in the metric `[queries, classes]`. */
  readonly 'query/distances': Tensor<'float64'>
}

/** The predict channels of `nearestCentroid`. */
export const CENTROID_PREDICT: ChannelTable<CentroidPredictChannels> = {
  'query/distances': onceChannel('the distance to each centroid', valueTypes.float64(['queries', 'classes'])),
  'query/score': CLASS_SCORE,
}

/** What lies behind the answer of `prototypeClassifier`. */
export interface PrototypePredictChannels extends ClassScorePredictChannels {
  /** The distance of each query to each class prototype, `values` `[queries, classes]`. */
  readonly 'query/distances': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `prototypeClassifier`. */
export const PROTOTYPE_PREDICT: ChannelTable<PrototypePredictChannels> = {
  'query/distances': perClass('the distance to each prototype'),
  'query/score': CLASS_SCORE,
}

/** What a fit of a metric learner can report, one value per step of its solver. */
export interface MetricFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/step': RealSteps
  readonly 'solver/transform': TensorSteps<'float64'>
}

/** What a fit of `largeMarginNearestNeighbour` can report. */
export interface LmnnFitChannels extends MetricFitChannels {
  readonly 'solver/impostors': RealSteps
}

const mapSteps = {
  'solver/gradNorm': real('the norm of the gradient', 'lower'),
  'solver/step': real('the step length the solver took'),
  'solver/transform': stepChannels.float64('the linear map', 'components', 'features'),
}

/** The fit channels of `neighbourhoodComponentsAnalysis`. */
export const NCA_FIT: ChannelTable<MetricFitChannels> = {
  'solver/objective': real('the expected number of rows classified right', 'higher'),
  ...mapSteps,
}

/** The fit channels of `largeMarginNearestNeighbour`. */
export const LMNN_FIT: ChannelTable<LmnnFitChannels> = {
  'solver/objective': real('the loss: the pull of target neighbours plus the hinge of impostors', 'lower'),
  'solver/impostors': real('impostor triplets inside the margin', 'lower'),
  ...mapSteps,
}

/** What lies behind a linear map of the row itself. */
export interface LinearMapPredictChannels {
  /** What each feature added to each component `[queries, features, components]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of the metric learners. */
export const LINEAR_MAP_PREDICT: ChannelTable<LinearMapPredictChannels> = {
  'query/contributions': onceChannel(
    'what each feature added to each component',
    valueTypes.float64(['queries', 'features', 'components']),
  ),
}

/** What lies behind the answer of `attributeClassifier`. */
export interface AttributePredictChannels {
  /** The probability of each attribute, `values` `[queries, attributes]`. */
  readonly 'query/attributes': { readonly values: Tensor<'float64'> }
  /** The log likelihood of each class asked about, `values` `[queries, classes]`. */
  readonly 'query/score': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `attributeClassifier`. */
export const ATTRIBUTE_PREDICT: ChannelTable<AttributePredictChannels> = {
  'query/attributes': onceChannel(
    'the probability of each attribute',
    valueTypes.record({ values: valueTypes.float64(['queries', 'attributes']) }),
  ),
  'query/score': perClass('the log likelihood of each class asked about'),
}
