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
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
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

/** What a fit of principal components records: `pca`, `sparsePca` and `probabilisticPca`. */
export interface PcaFitChannels {
  readonly 'solver/explained': RealSteps
  readonly 'solver/found': CountSteps
  readonly 'solver/components': TensorSteps
}

const components = (description: string) => float64(description, 'components', 'features')

/** The fit channels of {@link PcaFitChannels}. */
export const PCA_FIT: ChannelTable<PcaFitChannels> = {
  'solver/explained': real('the share of the variance explained by the components found so far', 'higher'),
  'solver/found': integer('the number of components found'),
  'solver/components': components('the axes found so far'),
}

/** {@link PcaFitChannels} and what power iteration records beside them: the inner work of each component. */
export interface PcaSolverFitChannels extends PcaFitChannels {
  readonly 'solver/rounds': CountSteps
  readonly 'solver/change': RealSteps
}

/** The fit channels of `pca`, which has a solver to choose. */
export const PCA_SOLVER_FIT: ChannelTable<PcaSolverFitChannels> = {
  ...PCA_FIT,
  'solver/rounds': onlyWhen('solver power', integer('power iterations that found the component')),
  'solver/change': onlyWhen('solver power', real('how far the iterate moved in the last power iteration', 'lower')),
}

/** What incremental PCA records at each batch. */
export interface IncrementalPcaFitChannels {
  readonly 'solver/seen': CountSteps
  readonly 'solver/explained': RealSteps
  readonly 'solver/components': TensorSteps
}

/** The fit channels of `incrementalPca`. */
export const INCREMENTAL_PCA_FIT: ChannelTable<IncrementalPcaFitChannels> = {
  'solver/seen': integer('the rows folded in so far'),
  'solver/explained': real('the share of the variance explained by the components', 'higher'),
  'solver/components': components('the principal axes so far'),
}

/** What Oja's rule records at each step. */
export interface OjaFitChannels {
  readonly 'solver/captured': RealSteps
  readonly 'solver/rate': RealSteps
  readonly 'solver/seen': CountSteps
  readonly 'solver/components': TensorSteps
}

/** The fit channels of `ojaPca`. */
export const OJA_FIT: ChannelTable<OjaFitChannels> = {
  'solver/captured': real('the share of the last batch’s variance the axes capture', 'higher'),
  'solver/rate': real('the step size of the last step'),
  'solver/seen': integer('the rows read so far'),
  'solver/components': components('the axes so far'),
}

/** What truncated SVD records. */
export interface TruncatedSvdFitChannels {
  readonly 'solver/explained': RealSteps
  readonly 'solver/components': TensorSteps
}

/** The fit channels of `truncatedSvd`. */
export const TRUNCATED_SVD_FIT: ChannelTable<TruncatedSvdFitChannels> = {
  'solver/explained': real('the share of the feature variance the components explain', 'higher'),
  'solver/components': components('the right singular vectors'),
}

/** What factor analysis records at each EM step. */
export interface FactorAnalysisFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/logLikelihood': RealSteps
  readonly 'solver/components': TensorSteps
}

/** The fit channels of `factorAnalysis`. */
export const FACTOR_ANALYSIS_FIT: ChannelTable<FactorAnalysisFitChannels> = {
  'solver/change': real('the gain in log likelihood of the step', 'lower'),
  'solver/logLikelihood': real('the log likelihood of the data', 'higher'),
  'solver/components': components('the factor loadings'),
}

/** What FastICA records. */
export interface FastIcaFitChannels {
  readonly 'solver/negentropy': RealSteps
  readonly 'solver/rounds': CountSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/unmixing': TensorSteps
}

/** The fit channels of `fastIca`. */
export const FAST_ICA_FIT: ChannelTable<FastIcaFitChannels> = {
  'solver/negentropy': real('the approximate negentropy of the sources', 'higher'),
  'solver/rounds': onlyWhen('algorithm deflation', integer('fixed-point iterations that found the component')),
  'solver/change': real('how far the unmixing rows turned this step (large before the first)'),
  'solver/unmixing': float64('the unmixing matrix of the whitened data', 'components', 'whitened'),
}

/** What NMF records at each update. */
export interface NmfFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/error': RealSteps
  readonly 'solver/components': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `nmf`. */
export const NMF_FIT: ChannelTable<NmfFitChannels> = {
  'solver/change': real('the fall in error since the last check over the starting error', 'lower'),
  'solver/error': real('the beta divergence between the data and W H', 'lower'),
  'solver/components': components('the non-negative components H'),
  'solver/weights': float64('the non-negative weights W', 'rows', 'components'),
}

/** What mini-batch NMF records at each batch. */
export interface MiniBatchNmfFitChannels {
  readonly 'solver/batchCost': RealSteps
  readonly 'solver/hChange': RealSteps
  readonly 'solver/noImprovement': CountSteps
  readonly 'solver/components': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The fit channels of `miniBatchNmf`. */
export const MINI_BATCH_NMF_FIT: ChannelTable<MiniBatchNmfFitChannels> = {
  'solver/batchCost': real('the mean cost (divergence and penalties) of the last batch', 'lower'),
  'solver/hChange': real('the relative change of the components over the last step'),
  'solver/noImprovement': integer('steps since the smoothed batch cost last improved'),
  'solver/components': components('the non-negative components H'),
  'solver/weights': float64('the non-negative weights W of all rows', 'rows', 'components'),
}

/** What latent Dirichlet allocation records at each step. */
export interface LdaFitChannels {
  readonly 'solver/change': RealSteps
  readonly 'solver/bound': RealSteps
  readonly 'solver/perplexity': RealSteps
  readonly 'solver/components': TensorSteps
  readonly 'solver/docTopic': TensorSteps
}

/** The fit channels of `latentDirichletAllocation`. */
export const LDA_FIT: ChannelTable<LdaFitChannels> = {
  'solver/change': real('how far the perplexity moved since it was last compared', 'lower'),
  'solver/bound': real('the variational lower bound on the log-likelihood of the corpus', 'higher'),
  'solver/perplexity': real('exp(-bound / words) of the corpus', 'lower'),
  'solver/components': float64('the topic-word parameters (lambda)', 'topics', 'words'),
  'solver/docTopic': float64('the topic proportions of each document', 'rows', 'topics'),
}

/** The paths a dictionary learner adds beside its fit channels: the curves of the atoms and how much each is used. */
export type DictionaryPath = 'dict/atoms' | 'dict/usage'

/** What both dictionary learners record at each step. */
interface AtomFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/sparsity': RealSteps
  readonly 'solver/coherence': RealSteps
  readonly 'solver/unused': CountSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/dictionary': TensorSteps
  readonly 'solver/codes': TensorSteps
}

/** What batch dictionary learning records. */
export interface DictionaryFitChannels extends AtomFitChannels {
  readonly 'solver/error': RealSteps
}

/** The fit channels of `dictionaryLearning`. */
export const DICTIONARY_FIT: ChannelTable<DictionaryFitChannels> = {
  'solver/objective': real('half the squared residual plus the penalty times the L1 norm of the codes', 'lower'),
  'solver/error': real('the Frobenius norm of the residual', 'lower'),
  'solver/sparsity': real('the mean number of nonzero codes per signal'),
  'solver/coherence': real('the largest absolute cosine between two atoms'),
  'solver/unused': integer('atoms replaced because no code used them'),
  'solver/change': real('the relative decrease of the objective in the iteration'),
  'solver/dictionary': float64('the atoms, one per row', 'atoms', 'features'),
  'solver/codes': float64('the sparse codes of the signals', 'rows', 'atoms'),
}

/** What online dictionary learning records at each minibatch. */
export interface MiniBatchDictionaryFitChannels extends AtomFitChannels {
  readonly 'solver/batchCost': RealSteps
}

/** The fit channels of `miniBatchDictionaryLearning`. */
export const MINI_BATCH_DICTIONARY_FIT: ChannelTable<MiniBatchDictionaryFitChannels> = {
  'solver/objective': real('the cost per signal: half the squared residual plus the penalty on the codes', 'lower'),
  'solver/batchCost': real('the cost per signal of the minibatch, before the atoms are updated', 'lower'),
  'solver/sparsity': real('the mean number of nonzero codes per signal of the batch'),
  'solver/coherence': real('the largest absolute cosine between two atoms'),
  'solver/change': real('the norm of the change of the atoms over the number of atoms'),
  'solver/unused': integer('atoms replaced because the statistics show no use of them'),
  'solver/dictionary': float64('the atoms, one per row', 'atoms', 'features'),
  'solver/codes': float64('the codes of the last minibatch', 'batch', 'atoms'),
}

/** What robust PCA records at each step. */
export interface RobustPcaFitChannels {
  readonly 'solver/residual': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/rank': CountSteps
  readonly 'solver/nonzero': RealSteps
  readonly 'solver/objective': RealSteps
  readonly 'solver/mu': RealSteps
  readonly 'solver/low': TensorSteps
  readonly 'solver/sparse': TensorSteps
}

/** The fit channels of `robustPca`. */
export const ROBUST_PCA_FIT: ChannelTable<RobustPcaFitChannels> = {
  'solver/residual': real('the norm of M - L - S over the norm of M', 'lower'),
  'solver/change': real('the penalty times the norm of the change of S, over the norm of M', 'lower'),
  'solver/rank': integer('the rank of the low-rank part'),
  'solver/nonzero': real('the fraction of entries of the sparse part that are not zero'),
  'solver/objective': real('the nuclear norm of L plus lambda times the one-norm of S', 'lower'),
  'solver/mu': real('the penalty of the augmented Lagrangian'),
  'solver/low': float64('the low-rank part', 'rows', 'features'),
  'solver/sparse': float64('the sparse part', 'rows', 'features'),
}

/** What a PLS or CCA fit records at each component. */
export interface PlsFitChannels {
  readonly 'solver/correlation': RealSteps
  readonly 'solver/xWeights': TensorSteps
}

/** The fit channels of `plsRegression`, `plsCanonical` and `cca`. */
export const PLS_FIT: ChannelTable<PlsFitChannels> = {
  'solver/correlation': real('the correlation between the x and y scores of the component just found'),
  'solver/xWeights': float64('the x weights found so far', 'components', 'features'),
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
