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
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { integer, real, int32, float64 } = stepChannels

/** What every recursive elimination reports. */
export interface EliminationChannels {
  /** The features still in. */
  readonly 'solver/nFeatures': CountSteps
}

/** What `stagedAlgorithm` writes. An estimator built on it reports the same counter as `solver/problems`. */
export interface ProblemCounterChannels {
  readonly problems: CountSteps
}

/** The channel table of `stagedAlgorithm`, for a plain run of it (`observedRun`). */
export const problemCounterChannels: ChannelTable<ProblemCounterChannels> = {
  problems: stepChannels.integer('binary problems solved so far', 'higher', 'progress'),
}

/** What `rowsAlgorithm` writes. An estimator built on it reports the same counter as `solver/rows`. */
export interface RowsCounterChannels {
  readonly rows: CountSteps
}

/** The channel table of `rowsAlgorithm`, for a plain run of it (`observedRun`). */
export const rowsCounterChannels: ChannelTable<RowsCounterChannels> = {
  rows: stepChannels.integer('training rows absorbed so far', 'higher', 'progress'),
}

/** What `naiveBayesAlgorithm` writes. */
export interface NaiveBayesChannels {
  readonly rows: RealSteps
  readonly accuracy: RealSteps
  readonly logLoss: RealSteps
}

/**
 * The channels of `naiveBayesAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { naiveBayesChannels } from 'omai-engine/learn'
 * Object.keys(naiveBayesChannels) // => ['rows', 'accuracy', 'logLoss']
 * ```
 */
export const naiveBayesChannels: ChannelTable<NaiveBayesChannels> = {
  rows: stepChannels.real('training rows absorbed so far', 'higher', 'progress'),
  accuracy: stepChannels.real('prequential accuracy: rows predicted right before they were absorbed', 'higher'),
  logLoss: stepChannels.real('mean log loss of each row’s class before it was absorbed', 'lower'),
}

/** One record of the `edge` channel. */
export type TanTreeEdge = { readonly parent: number; readonly child: number; readonly weight: number }

/** What `tanAlgorithm` writes. */
export interface TanChannels {
  readonly edges: RealSteps
  readonly weight: RealSteps
  readonly edge: Stepped<readonly TanTreeEdge[]>
}

/**
 * The channels of `tanAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { tanChannels } from 'omai-engine/learn'
 * Object.keys(tanChannels) // => ['edges', 'weight', 'edge']
 * ```
 */
export const tanChannels: ChannelTable<TanChannels> = {
  edges: stepChannels.real('edges in the class-conditional tree so far', 'higher'),
  weight: stepChannels.real('the conditional mutual information of the edge just added', 'lower'),
  edge: stepChannel(
    'the edge added to the tree',
    valueTypes.record({
      parent: valueTypes.integer('the feature already in the tree'),
      child: valueTypes.integer('the feature joined to it'),
      weight: valueTypes.real('its conditional mutual information'),
    }),
  ),
}

/** What `coTeachingAlgorithm` writes. */
export interface CoTeachingChannels {
  readonly keep: RealSteps
  readonly agreement: RealSteps
  readonly lossA: RealSteps
  readonly lossB: RealSteps
}

/**
 * The channels of `coTeachingAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { coTeachingChannels } from 'omai-engine/learn'
 * Object.keys(coTeachingChannels) // => ['keep', 'agreement', 'lossA', 'lossB']
 * ```
 */
export const coTeachingChannels: ChannelTable<CoTeachingChannels> = {
  keep: stepChannels.real('the fraction of rows each model keeps for the other'),
  agreement: stepChannels.real('the fraction of kept rows both models chose', 'higher'),
  lossA: stepChannels.real('model A’s mean loss on the rows model B chose', 'lower'),
  lossB: stepChannels.real('model B’s mean loss on the rows model A chose', 'lower'),
}

/** What `selfTrainingAlgorithm` writes. */
export interface SelfTrainingChannels {
  readonly labelled: RealSteps
  readonly added: RealSteps
  readonly meanConfidence: RealSteps
}

/**
 * The channels of `selfTrainingAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { selfTrainingChannels } from 'omai-engine/learn'
 * Object.keys(selfTrainingChannels) // => ['labelled', 'added', 'meanConfidence']
 * ```
 */
export const selfTrainingChannels: ChannelTable<SelfTrainingChannels> = {
  labelled: stepChannels.real('rows with a label, given or pseudo', 'higher'),
  added: stepChannels.real('pseudo-labels added this round'),
  meanConfidence: stepChannels.real('mean top probability of the pseudo-labels added this round'),
}

/** What `coTrainingAlgorithm` writes. */
export interface CoTrainingChannels {
  readonly labelled: RealSteps
  readonly added: RealSteps
  readonly disagreement: RealSteps
}

/**
 * The channels of `coTrainingAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { coTrainingChannels } from 'omai-engine/learn'
 * Object.keys(coTrainingChannels) // => ['labelled', 'added', 'disagreement']
 * ```
 */
export const coTrainingChannels: ChannelTable<CoTrainingChannels> = {
  labelled: stepChannels.real('rows with a label, given or pseudo', 'higher'),
  added: stepChannels.real('pseudo-labels added this round'),
  disagreement: stepChannels.real('fraction of the pool the two views label differently'),
}

/** What `triTrainingAlgorithm` writes. */
export interface TriTrainingChannels {
  readonly updated: RealSteps
  readonly errorA: RealSteps
  readonly errorB: RealSteps
  readonly errorC: RealSteps
}

/**
 * The channels of `triTrainingAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { triTrainingChannels } from 'omai-engine/learn'
 * Object.keys(triTrainingChannels) // => ['updated', 'errorA', 'errorB', 'errorC']
 * ```
 */
export const triTrainingChannels: ChannelTable<TriTrainingChannels> = {
  updated: stepChannels.real('members refitted this round'),
  errorA: stepChannels.real('estimated error of members B and C agreeing, on the labelled rows', 'lower'),
  errorB: stepChannels.real('estimated error of members A and C agreeing, on the labelled rows', 'lower'),
  errorC: stepChannels.real('estimated error of members A and B agreeing, on the labelled rows', 'lower'),
}

/** What `labelPropagationAlgorithm` and `labelSpreadingAlgorithm` write. */
export interface GraphLabelChannels {
  readonly change: RealSteps
  readonly clampedMass: RealSteps
}

/**
 * The channels of `labelPropagationAlgorithm` and `labelSpreadingAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { graphLabelChannels } from 'omai-engine/learn'
 * Object.keys(graphLabelChannels) // => ['change', 'clampedMass']
 * ```
 */
export const graphLabelChannels: ChannelTable<GraphLabelChannels> = {
  change: stepChannels.real('total absolute change of the label distributions this step', 'lower', 'change'),
  clampedMass: stepChannels.real('label mass on the labelled rows'),
}

/** What `laplacianRlsAlgorithm` writes. */
export interface LaplacianRlsChannels {
  readonly labelledError: RealSteps
  readonly smoothness: RealSteps
}

/**
 * The channels of `laplacianRlsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { laplacianRlsChannels } from 'omai-engine/learn'
 * Object.keys(laplacianRlsChannels) // => ['labelledError', 'smoothness']
 * ```
 */
export const laplacianRlsChannels: ChannelTable<LaplacianRlsChannels> = {
  labelledError: stepChannels.real('mean squared error of the expansion on the labelled rows', 'lower'),
  smoothness: stepChannels.real('the graph penalty f^T L f of the expansion over all rows', 'lower'),
}

/** What `dawidSkeneAlgorithm` writes. */
export interface DawidSkeneChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
}

/**
 * The channels of `dawidSkeneAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dawidSkeneChannels } from 'omai-engine/learn'
 * Object.keys(dawidSkeneChannels) // => ['logLikelihood', 'change']
 * ```
 */
export const dawidSkeneChannels: ChannelTable<DawidSkeneChannels> = {
  logLikelihood: stepChannels.real('marginal log-likelihood of the votes under the model', 'higher', 'objective'),
  change: stepChannels.real('gain in log-likelihood this step', undefined, 'change'),
}

/** What `labelModelAlgorithm` writes. */
export interface LabelModelChannels {
  readonly objective: RealSteps
  readonly change: RealSteps
  /** The largest change of a class prior in a step of the class-balance EM (once the accuracies have settled). */
  readonly priorChange: RealSteps
}

/**
 * The channels of `labelModelAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { labelModelChannels } from 'omai-engine/learn'
 * Object.keys(labelModelChannels) // => ['objective', 'change', 'priorChange']
 * ```
 */
export const labelModelChannels: ChannelTable<LabelModelChannels> = {
  objective: stepChannels.real('weighted squared error of the pairwise agreement moments', 'lower', 'objective'),
  change: stepChannels.real('largest change of a source’s centred accuracy this step', undefined, 'change'),
  priorChange: onlyWhen(
    'the class balance is estimated',
    stepChannels.real('largest change of a class prior in this step of the class-balance EM', undefined, 'change'),
  ),
}

/** What `multipleInstanceAlgorithm` writes. */
export interface MultipleInstanceChannels {
  readonly changes: RealSteps
  readonly positives: RealSteps
}

/**
 * The channels of `multipleInstanceAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { multipleInstanceChannels } from 'omai-engine/learn'
 * Object.keys(multipleInstanceChannels) // => ['changes', 'positives']
 * ```
 */
export const multipleInstanceChannels: ChannelTable<MultipleInstanceChannels> = {
  changes: stepChannels.real('instances that changed role this step', 'lower'),
  positives: stepChannels.real('instances treated as positive'),
}

/** What `ncaAlgorithm` writes. */
export interface NcaChannels {
  readonly objective: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly transform: TensorSteps<'float64'>
}

/**
 * The channels of `ncaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ncaChannels } from 'omai-engine/learn'
 * Object.keys(ncaChannels) // => ['objective', 'gradNorm', 'step', 'transform']
 * ```
 */
export const ncaChannels: ChannelTable<NcaChannels> = {
  objective: stepChannels.real(
    'expected number of points classified right by the soft neighbour rule',
    'higher',
    'objective',
  ),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
    'stationarity',
  ),
  step: stepChannels.real('the length of the last step', undefined, 'step'),
  transform: withRole('param', stepChannels.float64('the linear map', 'components', 'features')),
}

/** What `lmnnAlgorithm` writes. */
export interface LmnnChannels {
  readonly objective: RealSteps
  readonly impostors: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly transform: TensorSteps<'float64'>
}

/**
 * The channels of `lmnnAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lmnnChannels } from 'omai-engine/learn'
 * Object.keys(lmnnChannels) // => ['objective', 'impostors', 'gradNorm', 'step', 'transform']
 * ```
 */
export const lmnnChannels: ChannelTable<LmnnChannels> = {
  objective: stepChannels.real(
    'the LMNN loss: weighted pull of target neighbours plus hinge of impostors',
    'lower',
    'objective',
  ),
  impostors: stepChannels.real('impostor triplets inside the margin', 'lower'),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
    'stationarity',
  ),
  step: stepChannels.real('the length of the last step', undefined, 'step'),
  transform: withRole('param', stepChannels.float64('the linear map', 'components', 'features')),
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
export interface ProblemFitChannels extends PrefixedChannels<'solver', ProblemCounterChannels> {}

/** The fit channels of the multiclass, multilabel and multi-output reductions. */
export const PROBLEM_FIT: ChannelTable<ProblemFitChannels> = {
  ...prefixChannels('solver', problemCounterChannels),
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
  /** The problems the decision DAG asked, in order, `[queries, classes - 1]`; null for the other rules. */
  readonly 'query/path': Tensor<'int32'> | null
  /** `[queries, classes, classes]`: the probability of the row class against the column class; null without them. */
  readonly 'query/pairwise': Tensor<'float64'> | null
}

const perClass = (description: string) =>
  onceChannel(description, valueTypes.record({ values: valueTypes.float64(['queries', 'classes']) }))

/** The predict channels of `oneVsOne`. */
export const ONE_VS_ONE_PREDICT: ChannelTable<OneVsOnePredictChannels> = {
  'query/problems': problems,
  'query/votes': perClass('the votes each class got'),
  'query/score': perClass('the votes with the confidences as tie-break, which the label is read from'),
  'query/path': onceChannel(
    'the problems the decision DAG asked, in the order it asked them',
    valueTypes.nullable(valueTypes.int32(['queries', 'steps'])),
  ),
  'query/pairwise': onceChannel(
    'the probability of each class against each other, from the binary models',
    valueTypes.nullable(valueTypes.float64(['queries', 'classes', 'classes'])),
  ),
}

/** What lies behind the answer of `outputCode`. */
export interface OutputCodePredictChannels extends ProblemPredictChannels {
  /** The distance of the models' answers from each class's code word, by the decoding, `values` `[queries, classes]`. */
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
export interface RowsFitChannels extends PrefixedChannels<'solver', RowsCounterChannels> {}

/** The fit channels of the estimators that absorb their training rows one at a time. */
export const ROWS_FIT: ChannelTable<RowsFitChannels> = {
  ...prefixChannels('solver', rowsCounterChannels),
}

/** What a fit of `naiveBayes` or `aode` can report, one value per row counted. */
export interface PrequentialFitChannels extends PrefixedChannels<'solver', NaiveBayesChannels> {}

/** The fit channels of `naiveBayes` and `aode`. */
export const PREQUENTIAL_FIT: ChannelTable<PrequentialFitChannels> = {
  ...prefixChannels('solver', naiveBayesChannels),
}

/** What a fit of `treeAugmentedNaiveBayes` can report, one value per edge added to the tree. */
export interface TreeFitChannels extends PrefixedChannels<'solver', TanChannels> {}

/** The fit channels of `treeAugmentedNaiveBayes`. */
export const TREE_FIT: ChannelTable<TreeFitChannels> = {
  ...prefixChannels('solver', tanChannels),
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
export interface MetricFitChannels extends PrefixedChannels<'solver', NcaChannels> {}

/** What a fit of `largeMarginNearestNeighbour` can report. */
export interface LmnnFitChannels extends PrefixedChannels<'solver', LmnnChannels> {}

/** The fit channels of `neighbourhoodComponentsAnalysis`. */
export const NCA_FIT: ChannelTable<MetricFitChannels> = prefixChannels('solver', ncaChannels)

/** The fit channels of `largeMarginNearestNeighbour`. */
export const LMNN_FIT: ChannelTable<LmnnFitChannels> = prefixChannels('solver', lmnnChannels)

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

/** The sparsification quantities a KAN fit can report beside its training curves. */
export interface KanFitChannels {
  readonly 'kan/penalty': RealSteps
  readonly 'kan/l1': RealSteps
  readonly 'kan/entropy': RealSteps
  readonly 'kan/coef': RealSteps
  readonly 'kan/sparsity': RealSteps
}

/** The fit channels of `kanClassifier` and `kanRegressor` beside the trainer's. */
export const KAN_FIT: ChannelTable<KanFitChannels> = {
  'kan/penalty': real('the sparsification penalty added to the loss (weighted)'),
  'kan/l1': real('the sum of the edges’ mean magnitudes (before its weight)'),
  'kan/entropy': real('the per-layer entropy of the edges’ magnitudes, summed (before its weight)'),
  'kan/coef': real('the mean absolute coefficient of the edges, summed (before its weight)'),
  'kan/sparsity': real('the share of switched-on edges whose mean magnitude is negligible'),
}

/** The Bayesian quantities a Bayes by Backprop fit can report beside its training curves. */
export interface BayesFitChannels {
  readonly 'bnn/kl': RealSteps
  readonly 'bnn/nll': RealSteps
  readonly 'bnn/elbo': RealSteps
  readonly 'bnn/klWeight': RealSteps
  readonly 'bnn/posteriorScale': RealSteps
}

/** The fit channels of `bayesByBackpropClassifier` and `bayesByBackpropRegressor` beside the trainer's. */
export const BAYES_FIT: ChannelTable<BayesFitChannels> = {
  'bnn/kl': real('the KL divergence from the posterior to the prior, in nats'),
  'bnn/nll': real('the negative log-likelihood of the training set at weight draws', 'lower'),
  'bnn/elbo': real('the evidence lower bound of the training set', 'higher'),
  'bnn/klWeight': real('the weight of the KL term at this step'),
  'bnn/posteriorScale': real('the mean posterior standard deviation over all weights and biases'),
}

/** What lies behind the answer of a Bayesian network. */
export interface BayesPredictChannels {
  /** The output of the network with each weight at its mean `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
  /**
   * Over draws of the weights from the posterior, each `[queries, outputs]`: the mean, the standard deviation of a new
   * observation (`sd`, the spread of the weights and the noise together) and the variance the weights alone give
   * (`epistemic`).
   */
  readonly 'query/predictive': {
    readonly mean: Tensor<'float64'>
    readonly sd: Tensor<'float64'>
    readonly epistemic: Tensor<'float64'>
  }
}

const perOutput = valueTypes.float64(['queries', 'outputs'])

/** The predict channels of `bayesByBackpropClassifier` and `bayesByBackpropRegressor`. */
export const BAYES_PREDICT: ChannelTable<BayesPredictChannels> = {
  'query/score': onceChannel('the output of the network with each weight at its mean', perOutput),
  'query/predictive': onceChannel(
    'over posterior draws: the mean, the standard deviation of a new observation and the variance from the weights',
    valueTypes.record({ mean: perOutput, sd: perOutput, epistemic: perOutput }),
  ),
}

/** What `progressiveKan` can report while it trains, prunes and refines. */
export interface ProgressiveKanFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/parameters': CountSteps
  readonly 'solver/activeEdges': CountSteps
  readonly 'solver/grid': CountSteps
  readonly 'solver/stage': CountSteps
  readonly 'kan/sparsity': RealSteps
}

/** The fit channels of `progressiveKan`. */
export const PROGRESSIVE_KAN_FIT: ChannelTable<ProgressiveKanFitChannels> = {
  'solver/loss': real('the minibatch loss (with the penalties during a regularised stage)', 'lower'),
  'solver/gradNorm': real('the global gradient norm'),
  'solver/parameters': integer('the parameters of the current network'),
  'solver/activeEdges': integer('the edges switched on'),
  'solver/grid': integer('the grid size of the current stage'),
  'solver/stage': integer('the refinements done so far'),
  'kan/sparsity': real('the share of switched-on edges whose mean magnitude is negligible'),
}

/** What `coTeaching` can report round by round. */
export interface CoTeachingFitChannels extends PrefixedChannels<'solver', CoTeachingChannels> {}

/** The fit channels of `coTeaching`. */
export const CO_TEACHING_FIT: ChannelTable<CoTeachingFitChannels> = {
  ...prefixChannels('solver', coTeachingChannels),
}

/** What a query of `coTeaching` can report: model A answers, and this is model B's say. */
export interface CoTeachingPredictChannels {
  readonly 'query/peer': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `coTeaching`. */
export const CO_TEACHING_PREDICT: ChannelTable<CoTeachingPredictChannels> = {
  'query/peer': perClass('the second model’s class probabilities for the rows'),
}

/** What lies behind the answer of a sequence model. */
export interface SequencePredictChannels {
  /** The representation each position's logits are read from `[queries, positions, width]`. */
  readonly 'query/hidden': Tensor<'float64'>
}

/** The predict channels of `sequenceModelTrainer`. */
export const SEQUENCE_PREDICT: ChannelTable<SequencePredictChannels> = {
  'query/hidden': onceChannel(
    'the representation each position’s logits are read from',
    valueTypes.float64(['queries', 'positions', 'width']),
  ),
}

/** What lies behind the answer of a multi-layer perceptron. */
export interface NetworkPredictChannels {
  /** The network's output before the answers are read from it `[queries, outputs]`. */
  readonly 'query/score': Tensor<'float64'>
  /** The activations of the hidden layers side by side, and the column each layer starts at. */
  readonly 'query/activations': LayerValues
}

/** The outputs of a network's layers side by side, `values` `[queries, units]`, and where each layer starts. */
export interface LayerValues {
  readonly values: Tensor<'float64'>
  readonly offsets: Tensor<'int32'>
}

const layerValues = (description: string, axis: string) =>
  onceChannel(
    description,
    valueTypes.record({ values: valueTypes.float64(['queries', axis]), offsets: valueTypes.int32(['layers']) }),
  )

const networkScore = onceChannel(
  "the network's output before the answers are read from it",
  valueTypes.float64(['queries', 'outputs']),
)

/** The predict channels of `mlpClassifier` and `mlpRegressor`. */
export const NETWORK_PREDICT: ChannelTable<NetworkPredictChannels> = {
  'query/score': networkScore,
  'query/activations': layerValues('the activations of the hidden layers', 'units'),
}

/** What lies behind the answer of a Kolmogorov-Arnold network. */
export interface KanPredictChannels extends NetworkPredictChannels {
  /** The value on every edge, layer by layer and by source then target node, `values` `[queries, edges]`. */
  readonly 'query/edges': LayerValues
}

/** The predict channels of `kanClassifier`, `kanRegressor` and `progressiveKan`. */
export const KAN_PREDICT: ChannelTable<KanPredictChannels> = {
  ...NETWORK_PREDICT,
  'query/activations': layerValues('the values at the hidden nodes', 'units'),
  'query/edges': layerValues('the value on every edge', 'edges'),
}

/** What `selfTraining` can report round by round. */
export interface SelfTrainingFitChannels extends PrefixedChannels<'solver', SelfTrainingChannels> {}

/** The fit channels of `selfTraining`. */
export const SELF_TRAINING_FIT: ChannelTable<SelfTrainingFitChannels> = {
  ...prefixChannels('solver', selfTrainingChannels),
}

/** What a query of `selfTraining` can report. */
export interface SelfTrainingPredictChannels {
  /** The top probability of each row under the final model, what the selection rule compares. */
  readonly 'query/confidence': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `selfTraining`. */
export const SELF_TRAINING_PREDICT: ChannelTable<SelfTrainingPredictChannels> = {
  'query/confidence': onceChannel(
    'the top probability of each row under the final model',
    valueTypes.record({ values: valueTypes.float64(['queries']) }),
  ),
}

/** What `coTraining` can report round by round. */
export interface CoTrainingFitChannels extends PrefixedChannels<'solver', CoTrainingChannels> {}

/** The fit channels of `coTraining`. */
export const CO_TRAINING_FIT: ChannelTable<CoTrainingFitChannels> = {
  ...prefixChannels('solver', coTrainingChannels),
}

/** What a query of `coTraining` can report: each view's probabilities, which the answer multiplies. */
export interface CoTrainingPredictChannels {
  readonly 'query/views': { readonly a: Tensor<'float64'>; readonly b: Tensor<'float64'> }
}

const byClass = valueTypes.float64(['queries', 'classes'])

/** The predict channels of `coTraining`. */
export const CO_TRAINING_PREDICT: ChannelTable<CoTrainingPredictChannels> = {
  'query/views': onceChannel('the class probabilities of the two views', valueTypes.record({ a: byClass, b: byClass })),
}

/** What `triTraining` can report round by round. */
export interface TriTrainingFitChannels extends PrefixedChannels<'solver', TriTrainingChannels> {}

/** The fit channels of `triTraining`. */
export const TRI_TRAINING_FIT: ChannelTable<TriTrainingFitChannels> = {
  ...prefixChannels('solver', triTrainingChannels),
}

/** What a query of `triTraining` can report. */
export interface TriTrainingPredictChannels {
  /** The label each of the three members gives each row `[queries, members]`: the votes. */
  readonly 'query/members': { readonly values: Tensor<'float64'> }
  /** The mean probability of the members, which breaks ties, or `null` for a base without probabilities. */
  readonly 'query/score': { readonly values: Tensor<'float64'> } | null
}

/** The predict channels of `triTraining`. */
export const TRI_TRAINING_PREDICT: ChannelTable<TriTrainingPredictChannels> = {
  'query/members': onceChannel(
    'the label each of the three members gives each row',
    valueTypes.record({ values: valueTypes.float64(['queries', 'members']) }),
  ),
  'query/score': onceChannel(
    'the mean probability of the members, which breaks ties',
    valueTypes.nullable(valueTypes.record({ values: byClass })),
  ),
}

/** What a diffusion of labels over a graph can report step by step. */
export interface GraphLabelFitChannels extends PrefixedChannels<'solver', GraphLabelChannels> {}

/** The fit channels of `labelPropagation` and `labelSpreading`. */
export const GRAPH_LABEL_FIT: ChannelTable<GraphLabelFitChannels> = {
  ...prefixChannels('solver', graphLabelChannels),
}

/** What a query of a graph labelling can report. */
export interface GraphLabelPredictChannels {
  /** The weight of each training row for each query `[queries, rows]`: the kernel, or 1 for a neighbour. */
  readonly 'query/weights': Tensor<'float64'>
  /** The training rows' distributions summed with those weights `[queries, classes]`, before normalisation. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `labelPropagation` and `labelSpreading`. */
export const GRAPH_LABEL_PREDICT: ChannelTable<GraphLabelPredictChannels> = {
  'query/weights': onceChannel('the weight of each training row', valueTypes.float64(['queries', 'rows'])),
  'query/score': onceChannel("the training rows' label distributions summed with those weights", byClass),
}

/** What a Laplacian RLS fit can report: nothing at the start, then the solution's error and smoothness. */
export interface LaplacianRlsFitChannels extends PrefixedChannels<'solver', LaplacianRlsChannels> {}

/** The fit channels of `laplacianRlsClassifier` and `laplacianRlsRegressor`. */
export const LAPLACIAN_RLS_FIT: ChannelTable<LaplacianRlsFitChannels> = {
  ...prefixChannels('solver', laplacianRlsChannels),
}

/** What a query of a kernel expansion over the training rows can report. */
export interface LaplacianRlsPredictChannels {
  /** The kernel between each query and each training row `[queries, rows]`. */
  readonly 'query/kernel': Tensor<'float64'>
  /** The expansion's value `[queries, outputs]`, which the answer is read from. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `laplacianRlsClassifier` and `laplacianRlsRegressor`. */
export const LAPLACIAN_RLS_PREDICT: ChannelTable<LaplacianRlsPredictChannels> = {
  'query/kernel': onceChannel('the kernel to each training row', valueTypes.float64(['queries', 'rows'])),
  'query/score': onceChannel('the value of the expansion', valueTypes.float64(['queries', 'outputs'])),
}

/** What `s3vm` can report as it switches labels. */
export interface S3vmFitChannels {
  readonly 'solver/unlabelledWeight': RealSteps
  readonly 'solver/switches': CountSteps
  readonly 'solver/slackLabelled': RealSteps
  readonly 'solver/slackUnlabelled': RealSteps
}

/** The fit channels of `s3vm`. */
export const S3VM_FIT: ChannelTable<S3vmFitChannels> = {
  'solver/unlabelledWeight': real('the weight of the unlabelled rows’ margin violations'),
  'solver/switches': integer('label switches so far'),
  'solver/slackLabelled': real('margin slack of the labelled rows', 'lower'),
  'solver/slackUnlabelled': real('margin slack of the unlabelled rows under their current labels', 'lower'),
}

/** What a query of `s3vm` can report. */
export interface S3vmPredictChannels {
  /** The final model's decision function `[queries]`, whose sign is the answer. */
  readonly 'query/score': { readonly values: Tensor<'float64'> }
}

/** The predict channels of `s3vm`. */
export const S3VM_PREDICT: ChannelTable<S3vmPredictChannels> = {
  'query/score': onceChannel(
    "the final model's decision function",
    valueTypes.record({ values: valueTypes.float64(['queries']) }),
  ),
}

/** What the EM of `dawidSkene` can report step by step. */
export interface DawidSkeneFitChannels extends PrefixedChannels<'solver', DawidSkeneChannels> {}

/** The fit channels of `dawidSkene`. */
export const DAWID_SKENE_FIT: ChannelTable<DawidSkeneFitChannels> = {
  ...prefixChannels('solver', dawidSkeneChannels),
}

/** What the accuracy fit of `labelModel` can report step by step. */
export interface LabelModelFitChannels extends PrefixedChannels<'solver', LabelModelChannels> {}

/** The fit channels of `labelModel`. */
export const LABEL_MODEL_FIT: ChannelTable<LabelModelFitChannels> = {
  ...prefixChannels('solver', labelModelChannels),
}

/**
 * What lies behind the answer of a model over votes: its posterior is the softmax of the score over the classes.
 */
export interface VotePredictChannels {
  /** The log-likelihood of each source's vote under each class `[queries, sources, classes]`; 0 for an abstention. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The log prior plus the contributions of the sources `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
}

/** The predict channels of `dawidSkene` and `labelModel`. */
export const VOTE_PREDICT: ChannelTable<VotePredictChannels> = {
  'query/contributions': onceChannel(
    "the log-likelihood of each source's vote under each class",
    valueTypes.float64(['queries', 'sources', 'classes']),
  ),
  'query/score': onceChannel('the log prior plus what each source adds', valueTypes.float64(['queries', 'classes'])),
}

/** What an L-BFGS fit of a linear model can report step by step. */
export interface LinearLossFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/gradNorm': RealSteps
}

/** The fit channels of `puClassifier` and `labelProportionClassifier`. */
export const LINEAR_LOSS_FIT: ChannelTable<LinearLossFitChannels> = {
  'solver/loss': real('the loss being minimised, with its penalty', 'lower'),
  'solver/gradNorm': real('the norm of the gradient', 'lower'),
}

/** What a fit of `meanMapClassifier` can report. */
export interface MeanMapFitChannels extends LinearLossFitChannels {
  readonly 'solver/weights': TensorSteps
  readonly 'solver/classMeans': TensorSteps
  readonly 'solver/operator': TensorSteps
}

/** The fit channels of `meanMapClassifier`. */
export const MEAN_MAP_FIT: ChannelTable<MeanMapFitChannels> = {
  ...LINEAR_LOSS_FIT,
  'solver/weights': float64('the weights, the bias last', 'features', 'classes'),
  'solver/classMeans': float64('the mean row of each class as the bags give it, once', 'classes', 'features'),
  'solver/operator': float64('the mean operator, once', 'features', 'classes'),
}

/** What a fit of `entropyMinimisation` can report. */
export interface EntropyMinimisationFitChannels extends LinearLossFitChannels {
  readonly 'solver/crossEntropy': RealSteps
  readonly 'solver/entropy': RealSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `entropyMinimisation`. */
export const ENTROPY_MINIMISATION_FIT: ChannelTable<EntropyMinimisationFitChannels> = {
  ...LINEAR_LOSS_FIT,
  'solver/crossEntropy': real('the mean cross-entropy of the labelled rows', 'lower'),
  'solver/entropy': real('the mean entropy of the predictions on the unlabelled rows', 'lower'),
  'solver/weights': float64('the weights, the bias last', 'features', 'classes'),
}

/** What lies behind the score of `puClassifier`, whose sign is the answer. */
export interface PuPredictChannels {
  /** The bias plus the contributions `[queries]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its weight `[queries, features]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `puClassifier`. */
export const PU_PREDICT: ChannelTable<PuPredictChannels> = {
  'query/score': onceChannel('the linear score of each query', valueTypes.float64(['queries'])),
  'query/contributions': onceChannel('each feature times its weight', valueTypes.float64(['queries', 'features'])),
}

/** What lies behind the probabilities of `labelProportionClassifier`, the softmax of the score. */
export interface ProportionPredictChannels {
  /** The bias plus the contributions `[queries, classes]`. */
  readonly 'query/score': Tensor<'float64'>
  /** Each feature times its weight for each class `[queries, features, classes]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

/** The predict channels of `labelProportionClassifier`. */
export const PROPORTION_PREDICT: ChannelTable<ProportionPredictChannels> = {
  'query/score': onceChannel('the linear score of each class', valueTypes.float64(['queries', 'classes'])),
  'query/contributions': onceChannel(
    'each feature times its weight for each class',
    valueTypes.float64(['queries', 'features', 'classes']),
  ),
}

/** What the two stages of `elkanNoto` can report. */
export interface ElkanNotoFitChannels {
  readonly 'solver/labelFrequency': RealSteps
  readonly 'solver/prior': RealSteps
}

/** The fit channels of `elkanNoto`. */
export const ELKAN_NOTO_FIT: ChannelTable<ElkanNotoFitChannels> = {
  'solver/labelFrequency': real('c: the mean score of the held-out labelled positives'),
  'solver/prior': real('the estimated class prior'),
}

/** A base model's value for each query, which the answer is read from. */
export interface BaseScorePredictChannels {
  readonly 'query/score': { readonly values: Tensor<'float64'> }
}

const baseScore = (description: string): ChannelTable<BaseScorePredictChannels> => ({
  'query/score': onceChannel(description, valueTypes.record({ values: valueTypes.float64(['queries']) })),
})

/** The predict channels of `elkanNoto`. */
export const ELKAN_NOTO_PREDICT: ChannelTable<BaseScorePredictChannels> = baseScore(
  "the base classifier's probability that each query is labelled, before the division by c",
)

/** What the relabelling rounds of `multipleInstanceSvm` can report. */
export interface MultipleInstanceFitChannels extends PrefixedChannels<'solver', MultipleInstanceChannels> {}

/** The fit channels of `multipleInstanceSvm`. */
export const MULTIPLE_INSTANCE_FIT: ChannelTable<MultipleInstanceFitChannels> = {
  ...prefixChannels('solver', multipleInstanceChannels),
}

/** The predict channels of `multipleInstanceSvm`: what `predictBags` takes the largest of in each bag. */
export const MULTIPLE_INSTANCE_PREDICT: ChannelTable<BaseScorePredictChannels> = baseScore(
  "the base model's decision value of each instance",
)

/** What a fit of `stabilitySelection` can report, one value per subsample. */
export interface StabilityFitChannels {
  readonly 'stability/rows': TensorSteps<'int32'>
  readonly 'stability/selected': TensorSteps<'bool'>
  readonly 'stability/frequencies': TensorSteps<'float64'>
}

/** The fit channels of `stabilitySelection`. */
export const STABILITY_FIT: ChannelTable<StabilityFitChannels> = {
  'stability/rows': int32('the rows of the subsample', 'rows'),
  'stability/selected': stepChannels.bool('the features the selector chose on the subsample', 'features'),
  'stability/frequencies': float64('the share of subsamples so far that chose each feature', 'features'),
}
