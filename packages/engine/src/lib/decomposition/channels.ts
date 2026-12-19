/**
 * What the decomposition estimators can report: while fitting, what each algorithm records at every step (the typed form
 * of the paths of its contract); for a query, what lies between a row and its scores (the centred row, what each feature
 * added, the codes, the reconstruction). The interfaces give the type each channel is read as, and the tables beside them
 * are what the estimators declare.
 *
 * `query/contributions` is always what each feature added to the model's main answer: the scores of a transformer
 * (`transformed`), the prediction of a regressor (`predicted`), whose scores are then `query/scoreContributions`. Its
 * axes are `[queries, features]`, with the outputs or components last when there are several.
 *
 * @index structure The typed channels of the decomposition estimators.
 */

import type { Json } from '../base/index.ts'
import type {
  DirectValue,
  FittedFacts,
  Hyper,
  NoChannels,
  ObservableDirectEstimator,
  ObservableEstimator,
  RegressorAnswers,
  TransformerAnswers,
  Verbs,
} from '../learn/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { real, integer, float64 } = stepChannels

/**
 * A transformer on the observable base: its queries answer `transformed`. `F` and `Q` are the fit and predict
 * channels, `A` the answers, `K` the paths its contract adds beside the fit channels and `O` the options of its verbs.
 */
export type ObservableTransformer<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q = ProjectionPredictChannels,
  A = TransformerAnswers,
  K extends string = never,
  O = never,
> = ObservableEstimator<H, S, P, V, K, A, F, Q, NoChannels, NoChannels, O>

/** A transformer fitted in one call, on the direct observable surface: nothing to report while fitting. */
export type DirectTransformer<
  H extends Hyper,
  P extends Json,
  V extends Verbs & FittedFacts,
  Q,
  A = TransformerAnswers,
> = ObservableDirectEstimator<H, DirectValue<P, V>, A, NoChannels, Q>

/** The answers of a latent variable model's query. */
export interface LatentAnswers extends TransformerAnswers {
  /** The log density of each row under the model `[queries]`, what `scoreSamples` returns. */
  readonly logDensity: Tensor
}

/** The answers of a robust PCA query. */
export interface RobustPcaAnswers extends TransformerAnswers {
  /** The part of each row in the low-rank subspace `[queries, features]`, what `lowRank` returns. */
  readonly lowRank: Tensor
  /** The rest of each row `[queries, features]`, what `sparsePart` returns. */
  readonly sparsePart: Tensor
}

/** The answers of a regressor that works through scores: the prediction and the scores. */
export interface ScoreRegressorAnswers extends RegressorAnswers, TransformerAnswers {}

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What `pcaSvdAlgorithm` and `sparsePcaAlgorithm` write. */
export interface PcaChannels {
  readonly explained: RealSteps
  readonly found: CountSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `pcaSvdAlgorithm` and `sparsePcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pcaChannels } from 'omai-engine/decomposition'
 * Object.keys(pcaChannels) // => ['explained', 'found', 'components']
 * ```
 */
export const pcaChannels: ChannelTable<PcaChannels> = {
  explained: stepChannels.real('the share of the variance explained by the components found so far'),
  found: stepChannels.integer('the number of components found'),
  components: withRole('state', stepChannels.float64('the principal axes found so far', 'k', 'd')),
}

/** What `incrementalPcaAlgorithm` writes. */
export interface IncrementalPcaChannels {
  readonly seen: RealSteps
  readonly explained: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `incrementalPcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { incrementalPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(incrementalPcaChannels) // => ['seen', 'explained', 'components']
 * ```
 */
export const incrementalPcaChannels: ChannelTable<IncrementalPcaChannels> = {
  seen: stepChannels.real('the rows folded in so far'),
  explained: stepChannels.real('the share of the variance explained by the components'),
  components: withRole('state', stepChannels.float64('the principal axes so far', 'k', 'd')),
}

/** What `ojaPcaAlgorithm` writes. */
export interface OjaPcaChannels {
  readonly captured: RealSteps
  readonly rate: RealSteps
  readonly seen: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `ojaPcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ojaPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(ojaPcaChannels) // => ['captured', 'rate', 'seen', 'components']
 * ```
 */
export const ojaPcaChannels: ChannelTable<OjaPcaChannels> = {
  captured: stepChannels.real('the share of the last batch’s variance the axes capture', 'higher', 'objective'),
  rate: stepChannels.real('the step size of the last step'),
  seen: stepChannels.real('the rows read so far'),
  components: withRole('state', stepChannels.float64('the axes so far', 'k', 'd')),
}

/** What `truncatedSvdAlgorithm` writes. */
export interface TruncatedSvdChannels {
  readonly explained: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `truncatedSvdAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { truncatedSvdChannels } from 'omai-engine/decomposition'
 * Object.keys(truncatedSvdChannels) // => ['explained', 'components']
 * ```
 */
export const truncatedSvdChannels: ChannelTable<TruncatedSvdChannels> = {
  explained: stepChannels.real('the share of the feature variance the components explain'),
  components: withRole('state', stepChannels.float64('the right singular vectors', 'k', 'd')),
}

/** What `factorAnalysisAlgorithm` writes. */
export interface FactorAnalysisChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `factorAnalysisAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { factorAnalysisChannels } from 'omai-engine/decomposition'
 * Object.keys(factorAnalysisChannels) // => ['logLikelihood', 'change', 'components']
 * ```
 */
export const factorAnalysisChannels: ChannelTable<FactorAnalysisChannels> = {
  logLikelihood: stepChannels.real('the log likelihood of the data', 'higher', 'objective'),
  change: stepChannels.real('the gain in log likelihood of this step', 'lower', 'change'),
  components: withRole('state', stepChannels.float64('the factor loadings', 'k', 'd')),
}

/** What `fastIcaAlgorithm` writes. */
export interface FastIcaChannels {
  readonly negentropy: RealSteps
  readonly change: RealSteps
  readonly unmixing: TensorSteps<'float64'>
}

/**
 * The channels of `fastIcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fastIcaChannels } from 'omai-engine/decomposition'
 * Object.keys(fastIcaChannels) // => ['negentropy', 'change', 'unmixing']
 * ```
 */
export const fastIcaChannels: ChannelTable<FastIcaChannels> = {
  negentropy: stepChannels.real(
    'the approximate negentropy of the sources, which the fixed point maximises',
    'higher',
    'objective',
  ),
  change: stepChannels.real('how far the unmixing rows turned this step (large before the first)', undefined, 'change'),
  unmixing: withRole('state', stepChannels.float64('the unmixing matrix of the whitened data', 'k', 'k')),
}

/** What `nmfAlgorithm` writes. */
export interface NmfChannels {
  readonly error: RealSteps
  readonly change: RealSteps
  readonly components: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of `nmfAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { nmfChannels } from 'omai-engine/decomposition'
 * Object.keys(nmfChannels) // => ['error', 'change', 'components', 'weights']
 * ```
 */
export const nmfChannels: ChannelTable<NmfChannels> = {
  error: stepChannels.real('the beta divergence between the data and W H', 'lower', 'objective'),
  change: stepChannels.real(
    'the fall in error since the last check over the starting error, on the updates that check',
    'lower',
    'change',
  ),
  components: withRole('state', stepChannels.float64('the non-negative components H', 'k', 'd')),
  weights: withRole('state', stepChannels.float64('the non-negative weights W', 'n', 'k')),
}

/** What `miniBatchNmfAlgorithm` writes. */
export interface MiniBatchNmfChannels {
  readonly batchCost: RealSteps
  readonly hChange: RealSteps
  readonly noImprovement: RealSteps
  readonly components: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of `miniBatchNmfAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { miniBatchNmfChannels } from 'omai-engine/decomposition'
 * Object.keys(miniBatchNmfChannels).length // => 5
 * ```
 */
export const miniBatchNmfChannels: ChannelTable<MiniBatchNmfChannels> = {
  batchCost: stepChannels.real('the mean cost (divergence and penalties) of the last batch', 'lower', 'objective'),
  hChange: stepChannels.real('the relative change of the components over the last step', undefined, 'change'),
  noImprovement: stepChannels.real('steps since the smoothed batch cost last improved'),
  components: withRole('state', stepChannels.float64('the non-negative components H', 'components', 'features')),
  weights: withRole('state', stepChannels.float64('the non-negative weights W of all rows', 'rows', 'components')),
}

/** What `ldaAlgorithm` writes. */
export interface LdaChannels {
  readonly bound: RealSteps
  readonly perplexity: RealSteps
  readonly change: RealSteps
  readonly components: TensorSteps<'float64'>
  readonly docTopic: TensorSteps<'float64'>
}

/**
 * The channels of `ldaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ldaChannels } from 'omai-engine/decomposition'
 * Object.keys(ldaChannels) // => ['bound', 'perplexity', 'change', 'components', 'docTopic']
 * ```
 */
export const ldaChannels: ChannelTable<LdaChannels> = {
  bound: stepChannels.real('the variational lower bound on the log-likelihood of the corpus', 'higher', 'evidence'),
  perplexity: stepChannels.real('exp(-bound / words) of the corpus', 'lower'),
  change: stepChannels.real(
    'how far the perplexity moved since it was last compared: the stopping rule test, else evaluation',
    'lower',
    'change',
  ),
  components: withRole('state', stepChannels.float64('the topic-word parameters (lambda)', 'k', 'v')),
  docTopic: withRole('state', stepChannels.float64('the topic proportions of each document', 'n', 'k')),
}

/** What `dictionaryLearningAlgorithm` writes. */
export interface DictionaryLearningChannels {
  readonly objective: RealSteps
  readonly error: RealSteps
  readonly sparsity: RealSteps
  readonly coherence: RealSteps
  readonly unused: CountSteps
  readonly change: RealSteps
  readonly dictionary: TensorSteps<'float64'>
  readonly codes: TensorSteps<'float64'>
}

/**
 * The channels of `dictionaryLearningAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dictionaryLearningChannels } from 'omai-engine/decomposition'
 * Object.keys(dictionaryLearningChannels).length // => 8
 * ```
 */
export const dictionaryLearningChannels: ChannelTable<DictionaryLearningChannels> = {
  objective: stepChannels.real(
    'half the squared residual plus the penalty times the L1 norm of the codes',
    'lower',
    'objective',
  ),
  error: stepChannels.real('Frobenius norm of the residual X - C D', 'lower'),
  sparsity: stepChannels.real('mean number of nonzero codes per signal'),
  coherence: stepChannels.real('largest absolute cosine between two atoms'),
  unused: stepChannels.integer('atoms replaced because no code used them'),
  change: stepChannels.real('relative decrease of the objective in the iteration', undefined, 'change'),
  dictionary: withRole('param', stepChannels.float64('the atoms, one per row', 'k', 'd')),
  codes: withRole('state', stepChannels.float64('the sparse codes of the signals', 'n', 'k')),
}

/** What `miniBatchDictionaryLearningAlgorithm` writes. */
export interface MiniBatchDictionaryLearningChannels {
  readonly objective: RealSteps
  readonly batchCost: RealSteps
  readonly sparsity: RealSteps
  readonly coherence: RealSteps
  readonly change: RealSteps
  readonly unused: CountSteps
  readonly dictionary: TensorSteps<'float64'>
  readonly codes: TensorSteps<'float64'>
}

/**
 * The channels of `miniBatchDictionaryLearningAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { miniBatchDictionaryLearningChannels } from 'omai-engine/decomposition'
 * Object.keys(miniBatchDictionaryLearningChannels).length // => 8
 * ```
 */
export const miniBatchDictionaryLearningChannels: ChannelTable<MiniBatchDictionaryLearningChannels> = {
  objective: stepChannels.real(
    'cost per signal: half the squared residual plus the penalty on the codes',
    'lower',
    'objective',
  ),
  batchCost: stepChannels.real('cost per signal of the minibatch, before the atoms are updated', 'lower'),
  sparsity: stepChannels.real('mean number of nonzero codes per signal of the batch'),
  coherence: stepChannels.real('largest absolute cosine between two atoms'),
  change: stepChannels.real('norm of the atoms change over the number of atoms', undefined, 'change'),
  unused: stepChannels.integer('atoms replaced because the statistics show no use of them'),
  dictionary: withRole('param', stepChannels.float64('the atoms, one per row', 'k', 'd')),
  codes: withRole('state', stepChannels.float64('the codes of the last minibatch', 'm', 'k')),
}

/** What `robustPcaAlgorithm` writes. */
export interface RobustPcaChannels {
  readonly residual: RealSteps
  readonly change: RealSteps
  readonly rank: RealSteps
  readonly nonzero: RealSteps
  readonly objective: RealSteps
  readonly mu: RealSteps
  readonly low: TensorSteps<'float64'>
  readonly sparse: TensorSteps<'float64'>
}

/**
 * The channels of `robustPcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { robustPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(robustPcaChannels).length // => 8
 * ```
 */
export const robustPcaChannels: ChannelTable<RobustPcaChannels> = {
  residual: stepChannels.real('the norm of M - L - S over the norm of M', 'lower', 'residual'),
  change: stepChannels.real('the penalty times the norm of the change of S, over the norm of M', undefined, 'change'),
  rank: stepChannels.real('the rank of the low-rank part'),
  nonzero: stepChannels.real('the fraction of entries of the sparse part that are not zero'),
  objective: stepChannels.real('the nuclear norm of L plus lambda times the one-norm of S', 'lower', 'objective'),
  mu: stepChannels.real('the penalty of the augmented Lagrangian'),
  low: withRole('state', stepChannels.float64('the low-rank part', 'n', 'd')),
  sparse: withRole('state', stepChannels.float64('the sparse part', 'n', 'd')),
}

/** What `plsAlgorithm` writes. */
export interface PlsChannels {
  readonly correlation: RealSteps
  readonly xWeights: TensorSteps<'float64'>
}

/**
 * The channels of `plsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { plsChannels } from 'omai-engine/decomposition'
 * Object.keys(plsChannels) // => ['correlation', 'xWeights']
 * ```
 */
export const plsChannels: ChannelTable<PlsChannels> = {
  correlation: stepChannels.real('the correlation between the x and y scores of the component just found'),
  xWeights: withRole('state', stepChannels.float64('the x weights found so far', 'k', 'p')),
}

/** What `powerPcaAlgorithm` writes. */
export interface PowerPcaChannels {
  readonly explained: RealSteps
  readonly found: CountSteps
  readonly rounds: RealSteps
  readonly change: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of `powerPcaAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { powerPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(powerPcaChannels) // => ['explained', 'found', 'rounds', 'change', 'components']
 * ```
 */
export const powerPcaChannels: ChannelTable<PowerPcaChannels> = {
  explained: stepChannels.real('the share of the variance explained by the components found so far'),
  found: stepChannels.integer('the number of components found'),
  rounds: stepChannels.real('power iterations that found the component of this step'),
  change: stepChannels.real('how far the iterate moved in the last of them', 'lower', 'change'),
  components: withRole('state', stepChannels.float64('the principal axes found so far', 'k', 'd')),
}

/** What `fastIcaDeflationAlgorithm` writes. */
export interface FastIcaDeflationChannels {
  readonly negentropy: RealSteps
  readonly change: RealSteps
  readonly rounds: CountSteps
  readonly unmixing: TensorSteps<'float64'>
}

/**
 * The channels of `fastIcaDeflationAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fastIcaDeflationChannels } from 'omai-engine/decomposition'
 * Object.keys(fastIcaDeflationChannels) // => ['negentropy', 'change', 'rounds', 'unmixing']
 * ```
 */
export const fastIcaDeflationChannels: ChannelTable<FastIcaDeflationChannels> = {
  negentropy: stepChannels.real(
    'the approximate negentropy of the sources, which the fixed point maximises',
    'higher',
    'objective',
  ),
  change: stepChannels.real('how far the unmixing rows turned this step (large before the first)', undefined, 'change'),
  rounds: stepChannels.integer('fixed-point iterations that found the component of this step'),
  unmixing: withRole('state', stepChannels.float64('the unmixing rows found so far', 'j', 'k')),
}

/** What a fit of principal components records: `pca`, `sparsePca` and `probabilisticPca`. */
export interface PcaFitChannels extends PrefixedChannels<'solver', PcaChannels> {}

const components = (description: string) => float64(description, 'components', 'features')

/** The fit channels of {@link PcaFitChannels}. */
export const PCA_FIT: ChannelTable<PcaFitChannels> = {
  ...prefixChannels('solver', pcaChannels),
}

/** {@link PcaFitChannels} and what power iteration records beside them: the inner work of each component. */
export interface PcaSolverFitChannels
  extends PcaFitChannels,
    PrefixedChannels<'solver', Pick<PowerPcaChannels, 'rounds' | 'change'>> {}

/** The fit channels of `pca`, which has a solver to choose. */
export const PCA_SOLVER_FIT: ChannelTable<PcaSolverFitChannels> = {
  ...PCA_FIT,
  ...prefixChannels('solver', {
    rounds: onlyWhen('solver power', powerPcaChannels.rounds),
    change: onlyWhen('solver power', powerPcaChannels.change),
  }),
}

/** What incremental PCA records at each batch. */
export interface IncrementalPcaFitChannels extends PrefixedChannels<'solver', IncrementalPcaChannels> {}

/** The fit channels of `incrementalPca`. */
export const INCREMENTAL_PCA_FIT: ChannelTable<IncrementalPcaFitChannels> = {
  ...prefixChannels('solver', incrementalPcaChannels),
}

/** What Oja's rule records at each step. */
export interface OjaFitChannels extends PrefixedChannels<'solver', OjaPcaChannels> {}

/** The fit channels of `ojaPca`. */
export const OJA_FIT: ChannelTable<OjaFitChannels> = {
  ...prefixChannels('solver', ojaPcaChannels),
}

/** What truncated SVD records. */
export interface TruncatedSvdFitChannels extends PrefixedChannels<'solver', TruncatedSvdChannels> {}

/** The fit channels of `truncatedSvd`. */
export const TRUNCATED_SVD_FIT: ChannelTable<TruncatedSvdFitChannels> = {
  ...prefixChannels('solver', truncatedSvdChannels),
}

/** What factor analysis records at each EM step. */
export interface FactorAnalysisFitChannels extends PrefixedChannels<'solver', FactorAnalysisChannels> {}

/** The fit channels of `factorAnalysis`. */
export const FACTOR_ANALYSIS_FIT: ChannelTable<FactorAnalysisFitChannels> = {
  ...prefixChannels('solver', factorAnalysisChannels),
}

/** What FastICA records. */
export interface FastIcaFitChannels extends PrefixedChannels<'solver', FastIcaChannels> {
  readonly 'solver/rounds': CountSteps
}

/** The fit channels of `fastIca`. */
export const FAST_ICA_FIT: ChannelTable<FastIcaFitChannels> = {
  'solver/rounds': onlyWhen('algorithm deflation', fastIcaDeflationChannels.rounds),
  ...prefixChannels('solver', fastIcaChannels),
}

/** What NMF records at each update. */
export interface NmfFitChannels extends PrefixedChannels<'solver', NmfChannels> {}

/** The fit channels of `nmf`. */
export const NMF_FIT: ChannelTable<NmfFitChannels> = {
  ...prefixChannels('solver', nmfChannels),
}

/** What mini-batch NMF records at each batch. */
export interface MiniBatchNmfFitChannels extends PrefixedChannels<'solver', MiniBatchNmfChannels> {}

/** The fit channels of `miniBatchNmf`. */
export const MINI_BATCH_NMF_FIT: ChannelTable<MiniBatchNmfFitChannels> = {
  ...prefixChannels('solver', miniBatchNmfChannels),
}

/** What latent Dirichlet allocation records at each step. */
export interface LdaFitChannels extends PrefixedChannels<'solver', LdaChannels> {}

/** The fit channels of `latentDirichletAllocation`. */
export const LDA_FIT: ChannelTable<LdaFitChannels> = {
  ...prefixChannels('solver', ldaChannels),
}

/** The paths a dictionary learner adds beside its fit channels: the curves of the atoms and how much each is used. */
export type DictionaryPath = 'dict/atoms' | 'dict/usage'

/** What batch dictionary learning records. */
export interface DictionaryFitChannels extends PrefixedChannels<'solver', DictionaryLearningChannels> {}

/** The fit channels of `dictionaryLearning`. */
export const DICTIONARY_FIT: ChannelTable<DictionaryFitChannels> = {
  ...prefixChannels('solver', dictionaryLearningChannels),
}

/** What online dictionary learning records at each minibatch. */
export interface MiniBatchDictionaryFitChannels
  extends PrefixedChannels<'solver', MiniBatchDictionaryLearningChannels> {}

/** The fit channels of `miniBatchDictionaryLearning`. */
export const MINI_BATCH_DICTIONARY_FIT: ChannelTable<MiniBatchDictionaryFitChannels> = {
  ...prefixChannels('solver', miniBatchDictionaryLearningChannels),
}

/** What robust PCA records at each step. */
export interface RobustPcaFitChannels extends PrefixedChannels<'solver', RobustPcaChannels> {}

/** The fit channels of `robustPca`. */
export const ROBUST_PCA_FIT: ChannelTable<RobustPcaFitChannels> = {
  ...prefixChannels('solver', robustPcaChannels),
}

/** What a PLS or CCA fit records at each component. */
export interface PlsFitChannels extends PrefixedChannels<'solver', PlsChannels> {}

/** The fit channels of `plsRegression`, `plsCanonical` and `cca`. */
export const PLS_FIT: ChannelTable<PlsFitChannels> = {
  ...prefixChannels('solver', plsChannels),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

const rows = (description: string, ...axes: string[]) =>
  onceChannel(description, valueTypes.float64(['queries', ...axes]))

/** What each feature added to each score, for a linear map of the row itself. */
export interface ContributionPredictChannels {
  readonly 'query/contributions': Tensor<'float64'>
}

const CONTRIBUTIONS = rows('what each feature added to each score', 'features', 'components')

/** The predict channels of `truncatedSvd`, `randomProjection` and `robustPca`. */
export const CONTRIBUTION_PREDICT: ChannelTable<ContributionPredictChannels> = {
  'query/contributions': CONTRIBUTIONS,
}

/** What lies behind a projection of the centred row: `pca`, `incrementalPca`, `ojaPca` and `fastIca`. */
export interface ProjectionPredictChannels extends ContributionPredictChannels {
  readonly 'query/centred': Tensor<'float64'>
}

const CENTRED = rows('each row less the mean of the fit', 'features')

/** The predict channels of {@link ProjectionPredictChannels}. */
export const PROJECTION_PREDICT: ChannelTable<ProjectionPredictChannels> = {
  'query/centred': CENTRED,
  'query/contributions': CONTRIBUTIONS,
}

/** What lies behind a sparse PCA score: the projections before the ridge solve over the overlapping components. */
export interface SparsePcaPredictChannels {
  readonly 'query/centred': Tensor<'float64'>
  readonly 'query/projections': Tensor<'float64'>
}

/** The predict channels of `sparsePca`. */
export const SPARSE_PCA_PREDICT: ChannelTable<SparsePcaPredictChannels> = {
  'query/centred': CENTRED,
  'query/projections': rows('the projection of each centred row on each component', 'components'),
}

/** What lies behind a latent variable model's posterior mean and log density. */
export interface LatentPredictChannels {
  readonly 'query/centred': Tensor<'float64'>
  readonly 'query/projections': Tensor<'float64'>
  readonly 'query/mahalanobis': Tensor<'float64'>
}

/** The predict channels of `probabilisticPca` and `factorAnalysis`. */
export const LATENT_PREDICT: ChannelTable<LatentPredictChannels> = {
  'query/centred': CENTRED,
  'query/projections': rows('the noise-weighted projections, before the posterior covariance', 'components'),
  'query/mahalanobis': rows('the squared Mahalanobis distance of each row from the mean'),
}

/** What the solve behind an NMF transform did. */
export interface NmfPredictChannels {
  readonly 'query/reconstruction': Tensor<'float64'>
  readonly 'query/iterations': number
}

const RECONSTRUCTION = rows('each row rebuilt from its scores', 'features')

/** The predict channels of `nmf` and `miniBatchNmf`. */
export const NMF_PREDICT: ChannelTable<NmfPredictChannels> = {
  'query/reconstruction': RECONSTRUCTION,
  'query/iterations': onceChannel('the updates the solve for the weights took', valueTypes.integer()),
}

/** What lies behind the topic proportions of a document. */
export interface LdaPredictChannels {
  readonly 'query/gamma': Tensor<'float64'>
}

/** The predict channels of `latentDirichletAllocation`. */
export const LDA_PREDICT: ChannelTable<LdaPredictChannels> = {
  'query/gamma': rows('the variational Dirichlet parameters of each document, before normalising', 'topics'),
}

/** What lies behind a sparse code: the signed codes and what they rebuild. */
export interface CodingPredictChannels {
  readonly 'query/codes': Tensor<'float64'>
  readonly 'query/reconstruction': Tensor<'float64'>
}

/** The predict channels of the sparse coders and dictionary learners. */
export const CODING_PREDICT: ChannelTable<CodingPredictChannels> = {
  'query/codes': rows('the signed code of each row, before any split of signs', 'atoms'),
  'query/reconstruction': RECONSTRUCTION,
}

/** What lies behind the x scores of `plsCanonical`, `cca` and `plsSvd`. */
export interface PlsPredictChannels extends ContributionPredictChannels {
  readonly 'query/standardised': Tensor<'float64'>
}

const STANDARDISED = rows('each row centred and scaled as in the fit', 'features')

/** The predict channels of {@link PlsPredictChannels}. */
export const PLS_PREDICT: ChannelTable<PlsPredictChannels> = {
  'query/standardised': STANDARDISED,
  'query/contributions': CONTRIBUTIONS,
}

/** What lies behind a regressor that works through scores: both breakdowns of the row. */
export interface ScoreRegressorPredictChannels {
  readonly 'query/contributions': Tensor<'float64'>
  readonly 'query/scoreContributions': Tensor<'float64'>
}

/** What lies behind the answers of `plsRegression` and `pcr`. */
export interface StandardisedRegressorPredictChannels extends ScoreRegressorPredictChannels {
  readonly 'query/standardised': Tensor<'float64'>
}

const SCORE_CONTRIBUTIONS = rows('what each feature added to each score', 'features', 'components')

/** The predict channels of `plsRegression`. */
export const PLS_REGRESSION_PREDICT: ChannelTable<StandardisedRegressorPredictChannels> = {
  'query/standardised': STANDARDISED,
  'query/contributions': rows('what each feature added to each target of the prediction', 'features', 'targets'),
  'query/scoreContributions': SCORE_CONTRIBUTIONS,
}

/** The predict channels of `pcr`, whose one target gives its contributions no last axis. */
export const PCR_PREDICT: ChannelTable<StandardisedRegressorPredictChannels> = {
  'query/standardised': STANDARDISED,
  'query/contributions': rows('what each feature added to the prediction', 'features'),
  'query/scoreContributions': SCORE_CONTRIBUTIONS,
}

/** What lies behind the answers of `reducedRankRegression`. */
export interface ReducedRankPredictChannels extends ScoreRegressorPredictChannels {
  readonly 'query/centred': Tensor<'float64'>
}

/** The predict channels of `reducedRankRegression`. */
export const REDUCED_RANK_PREDICT: ChannelTable<ReducedRankPredictChannels> = {
  'query/centred': CENTRED,
  'query/contributions': rows('what each feature added to each target of the prediction', 'features', 'targets'),
  'query/scoreContributions': SCORE_CONTRIBUTIONS,
}
